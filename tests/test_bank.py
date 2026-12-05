import json

import numpy as np

from memjudge import methods
from memjudge.data import load_episodes
from memjudge.data.bank import export_bank, load_bank
from memjudge.data.episodes import TaskEpisode
from memjudge.data.splits import type_folds
from memjudge.features import video
from memjudge.features.proprio import backward_velocity
from memjudge.memory import VIDEO

CAMS = ("logitech_1", "logitech_2")


def _episodes(n=24):
    """BotFails-like episodes: 6-d SO-100 signals (causal velocity), zero-width effort, annotations in `events`."""
    rng = np.random.default_rng(0)
    eps = []
    for i in range(n):
        frames, fail = 120 + 5 * i, i % 3 != 0
        sig = {k: rng.normal(size=(frames, 6)).astype(np.float32) for k in ("state", "action")}
        sig["velocity"] = backward_velocity(sig["state"], 30.0)
        sig["effort"] = np.zeros((frames, 0), np.float32)
        eps.append(TaskEpisode(
            index=i, task="a" if i < n // 2 else "b", success=not fail, fps=30.0, num_frames=frames,
            avoid_frame=70 if fail else None, correct_frame=145 if fail else None,
            failure_type="drop" if fail else None, videos={}, signals=sig, dataset="botfails", cameras=CAMS,
            order=i, events={"split": "train" if i % 4 == 0 else "test", "type_group": i % 2}))
    return eps


def test_bank_round_trip_reproduces_episodes_and_scores(tmp_path, monkeypatch):
    eps = _episodes()
    rng = np.random.default_rng(1)
    for e in eps:  # extracted features, as step 1 writes them
        for cam in CAMS:
            x = rng.normal(size=(len(e.t), 16)).astype(np.float16)
            p = video.cache_path(tmp_path / "cache", VIDEO, e, cam)
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, x)
            e.features[VIDEO, cam] = x
    export_bank(eps, tmp_path / "bank" / "botfails", "botfails", tmp_path / "cache", log=lambda m: None)

    bank = load_bank(tmp_path / "bank" / "botfails")
    assert bank.features["vjepa2"].shape == (sum(len(e.t) for e in eps), 2, 16)
    loaded = bank.task_episodes()
    for a, b in zip(eps, loaded):
        assert (a.index, a.task, a.success, a.spans, a.rec) == (b.index, b.task, b.success, b.spans, b.rec)
        assert (a.y == b.y).all() and json.dumps(a.events, sort_keys=True) == json.dumps(b.events, sort_keys=True)
        assert all(np.array_equal(a.signals[k], b.signals[k]) for k in a.signals)

    cfg = methods.CMR
    direct = methods.run(cfg, type_folds(eps, "seen"))
    monkeypatch.setenv("FEATURE_ROOT", str(tmp_path / "bank"))
    from_bank = load_episodes("botfails")
    assert [e.index for e in from_bank] == [e.index for e in eps]
    again = methods.run(cfg, type_folds(from_bank, "seen"))
    assert np.allclose(direct.score, again.score)
