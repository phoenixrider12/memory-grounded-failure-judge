import numpy as np
import pytest

from conftest import BLOCKS
from memjudge import methods
from memjudge.data.splits import block_folds
from memjudge.eval import auroc
from memjudge.memory import Embedder, TaskMemory, select_memory
from memjudge.scores import (ClassifierConfig, EnsembleConfig, OneClassConfig, RetrievalConfig, RetrievalScore,
                             make)


def _auc(df):
    return auroc(df.score[df.y == 1], df.score[df.y == 0])


@pytest.mark.parametrize("cfg", [
    RetrievalConfig("cmr", k=5, blocks=BLOCKS),
    RetrievalConfig("failures", k=5, blocks=BLOCKS),
    RetrievalConfig("vote", k=5, temp=0.1, blocks=BLOCKS),
    ClassifierConfig(blocks=BLOCKS),
    EnsembleConfig((RetrievalConfig("cmr", k=5, blocks=BLOCKS), ClassifierConfig(blocks=BLOCKS))),
    OneClassConfig("mahalanobis", blocks=BLOCKS),
], ids=lambda c: type(c).__name__ + getattr(c, "score", ""))
def test_scores_detect_separable_failures(episodes, cfg):
    folds = block_folds(episodes, k=2, block=4, buffer=0)
    assert _auc(methods.run(cfg, folds)) > 0.9


def test_cmr_is_the_difference_of_its_halves(episodes):
    memory = episodes[:20]
    ep = episodes[21]
    cmr = make(RetrievalConfig("cmr", k=5, blocks=BLOCKS), memory)(ep)
    succ = make(RetrievalConfig("successes", k=5, blocks=BLOCKS), memory)(ep)
    fail = make(RetrievalConfig("failures", k=5, blocks=BLOCKS), memory)(ep)
    assert np.allclose(cmr, fail + succ)


def test_novelty_without_failures_in_memory_is_still_a_score(episodes):
    nominal = [e for e in episodes if e.success][:10]
    scorer = RetrievalScore(RetrievalConfig("successes", k=5, blocks=BLOCKS), nominal)
    assert np.isfinite(scorer(episodes[1])).all()


def test_ignored_windows_are_left_out_of_memory(episodes):
    eps = episodes[:6]
    eps[1].events = {**eps[1].events, "ignore": [[0, 10_000]]}
    emb = Embedder(BLOCKS, eps)
    full = TaskMemory.build(emb, eps, skip_ignored=False)
    kept = TaskMemory.build(emb, eps, skip_ignored=True)
    assert len(full.y) - len(kept.y) == len(eps[1].t) and 1 not in kept.ep


def test_select_memory_keeps_failures_and_the_budget(episodes):
    mem = TaskMemory.build(Embedder(BLOCKS, episodes), episodes)
    n_nom, n_fail = int((mem.y == 0).sum()), int((mem.y == 1).sum())
    for how in ("random", "kcenter", "hard"):
        idx = select_memory(mem, 0.25, how)
        assert int((mem.y[idx] == 1).sum()) == n_fail
        assert int((mem.y[idx] == 0).sum()) == round(0.25 * n_nom), how
