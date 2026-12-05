import dataclasses

import numpy as np

from memjudge import eval as ev
from memjudge import methods
from memjudge.data.splits import block_folds
from memjudge.experiments.memory_editing import causes, with_spans
from memjudge.scores import RetrievalConfig

from conftest import BLOCKS


def test_auroc():
    assert ev.auroc([2, 3], [0, 1]) == 1.0 and ev.auroc([1], [1]) == 0.5 and np.isnan(ev.auroc([], [1]))


def test_detection_counts_detections_delays_and_false_alarms():
    t = np.arange(1.0, 20.0, 0.5)
    score = np.zeros_like(t)
    score[(t >= 10.5) & (t < 12)] = 1.0  # failure segment [10, 13): first alarm 0.5 s after onset
    score[np.isclose(t, 3.0)] = 1.0  # one isolated false alarm in nominal time
    label = np.where((t >= 10) & (t < 13), 1, np.where((t >= 8) & (t < 10) | (t >= 13) & (t < 14), -1, 0))
    ep = ev.Episode(0, "a", 0, t, score, label, [(10.0, 13.0)], [], (label == 0).sum() * 0.5 / 60)
    m = ev.evaluate([ep], lambda e: 0.5)
    assert m["detected"] == 1.0 and m["delay_median_s"] == 0.5 and m["early"] == 0.0
    assert np.isclose(m["false_alarms_per_min"], 1 / ep.nominal_min) and m["alarm_precision"] == 0.5


def test_saved_runs_give_the_same_metrics(episodes, tmp_path):
    folds = block_folds(episodes, k=2, block=4, buffer=0)
    df = methods.run(RetrievalConfig("cmr", k=5, blocks=BLOCKS), folds)
    by = {e.index: e for f in folds for e in f.eval}
    ev.save_run(df, by, tmp_path / "run")
    direct, loaded = ev.task_metrics(ev.episodes(df, by)), ev.task_metrics(ev.load_run(tmp_path / "run"))
    assert direct == loaded and direct[0]["curve/window_auroc"] > 0.9


def test_storeback_removes_a_cause_without_relabeling_it(episodes):
    ep = dataclasses.replace(episodes[1], fail_spans=((100, 120), (150, 170)),
                             events={"errors": [{"reason": "drop"}, {"reason": "collision"}], "ignore": []})
    kept = with_spans(ep, [1], [0])  # drop the "drop" error: its span becomes ignored, not nominal
    assert causes(kept) == ["collision"] and kept.spans == ((150, 170),)
    assert [100, 120] in kept.events["ignore"]
