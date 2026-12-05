import numpy as np

from memjudge.data.episodes import TaskEpisode
from memjudge.data.splits import block_folds, type_folds
from memjudge.features.proprio import backward_velocity


def _ep(index, task="a", success=False, n=250, avoid=150, correct=200):
    return TaskEpisode(index=index, task=task, success=success, fps=25.0, num_frames=n,
                       avoid_frame=None if success else avoid, correct_frame=None if success else correct,
                       failure_type=None if success else "gripper state", videos={}, signals={})


def test_window_grid_is_causal_and_labels_follow_the_onset():
    ep = _ep(0)
    assert ep.t[0] == 1.0 and np.allclose(np.diff(ep.t), 0.5, atol=1 / 25)
    assert ep.end_frames.max() <= ep.num_frames - 1
    assert (ep.y == (ep.end_frames >= 150)).all()
    assert ep.grid.start(30, 25.0) == 0 and ep.grid.start(100, 25.0) == 51  # (end - 2 s, end]


def test_multi_span_labels_and_time_to_failure():
    ep = TaskEpisode(index=0, task="a", success=False, fps=30.0, num_frames=900, avoid_frame=None, correct_frame=None,
                     failure_type=None, videos={}, signals={}, fail_spans=((100, 160), (400, 460)), dataset="agibot")
    f = ep.end_frames
    assert (ep.y == (((f >= 100) & (f < 160)) | ((f >= 400) & (f < 460)))).all()
    i = np.flatnonzero(f >= 160)[0]  # first window after span 1: time to span 2
    assert np.isclose(ep.ttf[i], (400 - f[i]) / 30) and np.isinf(ep.ttf[-1])
    assert ((ep.ttf <= 0) == (ep.y == 1)).all()  # the kNN vote counts failing windows


def test_ignored_windows():
    ep = _ep(0)
    ep.events["ignore"] = [[100, 140]]
    f = ep.end_frames
    assert (ep.ignored() == ((f >= 100) & (f < 140))).all()


def test_block_folds_cover_everything_once_and_keep_a_buffer():
    eps = [_ep(i) for i in range(100)] + [_ep(1000 + i, task="b") for i in range(40)]
    folds = block_folds(eps, k=4, block=10, buffer=3)
    assert sorted(e.index for f in folds for e in f.eval) == sorted(e.index for e in eps)
    for f in folds:
        ev = {(e.task, e.index) for e in f.eval}
        for m in f.memory:
            assert all(t != m.task or abs(i - m.index) > 3 for t, i in ev)


def test_type_folds_hold_out_types_and_keep_training_demos(episodes):
    train = {e.index for e in episodes if e.events["split"] == "train"}
    for mode in ("seen", "unseen", "nominal"):
        folds = type_folds(episodes, mode)
        assert sorted(x.index for f in folds for x in f.eval) == sorted(e.index for e in episodes
                                                                         if e.index not in train)
        for f in folds:
            assert train <= {x.index for x in f.memory}
            assert not {x.index for x in f.eval} & {x.index for x in f.memory}
            if mode == "unseen":
                held = {x.events["type_group"] for x in f.eval}
                assert not any(x.events["type_group"] in held for x in f.memory if x.index not in train)


def test_backward_velocity_is_causal():
    s = np.cumsum(np.ones((5, 2), np.float32), 0)
    v = backward_velocity(s, 10.0)
    assert (v[0] == 0).all() and np.allclose(v[1:], 10.0)
    s2 = s.copy()
    s2[3:] = 0  # changing the future leaves the past unchanged
    assert np.array_equal(backward_velocity(s2, 10.0)[:3], v[:3])
