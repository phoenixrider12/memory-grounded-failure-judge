"""Ways of reading a task's memory as a failure score (higher = more failure-like). All use the same embedding
(memory.Embedder) and the same memory; normalization and any fitted model use the memory only.

Retrieval scores (RetrievalConfig.score), with F_k / N_k the k most similar stored failure / nominal windows:
  cmr        Contrastive Memory Retrieval (Eq. 2): mean similarity to F_k minus mean similarity to N_k
  successes  successes-only novelty (AESOP-like): minus the mean similarity to N_k
  failures   failures-only (RoboFailRing-like): mean similarity to F_k
  vote       softmax(similarity / temp)-weighted share of failing windows among the k nearest windows
With k = 1 the means become the single nearest window (the "max" variants).
Learned on the same memory:
  Classifier       logistic regression on the labeled memory windows
  OneClass         successes-only baselines fit on the nominal windows: Mahalanobis distance (Ledoit-Wolf), RND
                   (random network distillation, the OOD score of FIPER)
  Ensemble         members' scores standardized with their own scores on held-out memory, then averaged
                   (CMR + classifier)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from memjudge.memory import FUSED, Embedder, TaskMemory


@dataclass(frozen=True)
class RetrievalConfig:
    score: str = "cmr"  # cmr | successes | failures | vote
    k: int = 10
    temp: float = 0.02  # vote: softmax temperature
    blocks: tuple = FUSED
    skip_ignored: bool = True  # memory leaves out windows in ignored intervals


@dataclass(frozen=True)
class ClassifierConfig:
    C: float = 1.0  # inverse L2 strength
    blocks: tuple = FUSED
    skip_ignored: bool = True


@dataclass(frozen=True)
class OneClassConfig:
    kind: str = "mahalanobis"  # mahalanobis | rnd
    seed: int = 0
    blocks: tuple = FUSED
    skip_ignored: bool = True
    hidden: int = 512
    out: int = 128
    epochs: int = 100
    patience: int = 5


@dataclass(frozen=True)
class EnsembleConfig:
    members: tuple
    seed: int = 0


class RetrievalScore:
    def __init__(self, cfg: RetrievalConfig, memory_eps):
        self.cfg = cfg
        self.embed = Embedder(cfg.blocks, memory_eps)
        self.mem = TaskMemory.build(self.embed, memory_eps, cfg.skip_ignored)

    def __call__(self, ep) -> np.ndarray:
        cfg, mem = self.cfg, self.mem
        S = self.embed(ep) @ mem.X.T
        fail, nom = mem.y == 1, mem.y == 0
        score = np.zeros(len(S))
        for i in range(len(S)):
            if cfg.score == "vote":
                k = min(cfg.k, len(S[i]))
                top = np.argpartition(-S[i], k - 1)[:k]
                w = np.exp((S[i, top] - S[i, top].max()) / cfg.temp)
                w /= w.sum()
                score[i] = w @ fail[top]
                continue
            f = np.sort(S[i, fail])[::-1][:cfg.k]  # similarities to F_k (an empty half scores -1)
            n = np.sort(S[i, nom])[::-1][:cfg.k]  # similarities to N_k
            # float32 means, their difference taken in float64
            f_mean, n_mean = float(f.mean()) if len(f) else -1.0, float(n.mean()) if len(n) else -1.0
            score[i] = {"cmr": f_mean - n_mean, "successes": -n_mean, "failures": f_mean}[cfg.score]
        return score


class Classifier:
    def __init__(self, cfg: ClassifierConfig, memory_eps):
        from sklearn.linear_model import LogisticRegression

        self.embed = Embedder(cfg.blocks, memory_eps)
        mem = TaskMemory.build(self.embed, memory_eps, cfg.skip_ignored)
        self.clf = None
        if 0 < mem.y.sum() < len(mem.y):
            self.clf = LogisticRegression(C=cfg.C, class_weight="balanced", max_iter=2000).fit(mem.X, mem.y)

    def __call__(self, ep) -> np.ndarray:
        if self.clf is None:
            return np.zeros(len(ep.t))
        return self.clf.decision_function(self.embed(ep))


def _mlp(d_in, hidden, d_out):
    import torch.nn as nn

    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, d_out))


class OneClass:
    """Fit on the memory's nominal windows only; score = how unlike nominal execution a window is."""

    def __init__(self, cfg: OneClassConfig, memory_eps):
        self.cfg = cfg
        self.embed = Embedder(cfg.blocks, memory_eps)
        mem = TaskMemory.build(self.embed, memory_eps, cfg.skip_ignored)
        X = mem.X[mem.y == 0].astype(np.float64)
        if cfg.kind == "mahalanobis":
            from sklearn.covariance import LedoitWolf

            lw = LedoitWolf().fit(X)
            self.mu, self.P = lw.location_, lw.precision_
        elif cfg.kind == "rnd":
            self._fit_rnd(X.astype(np.float32))
        else:
            raise ValueError(cfg.kind)

    def _fit_rnd(self, X):
        """A fixed random target MLP and a predictor MLP of the same shape trained with MSE on the nominal windows
        (early stopping on 10% of them). Runs on the GPU when there is one (results differ slightly from CPU)."""
        import torch

        cfg = self.cfg
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        g = torch.Generator().manual_seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        self.target = _mlp(X.shape[1], cfg.hidden, cfg.out).to(dev).eval()
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.pred = _mlp(X.shape[1], cfg.hidden, cfg.out).to(dev)
        perm = torch.randperm(len(X), generator=g).numpy()
        n_val = max(1, len(X) // 10)
        Xt = torch.from_numpy(X[perm[n_val:]]).to(dev)
        Xv = torch.from_numpy(X[perm[:n_val]]).to(dev)
        with torch.no_grad():
            Yt, Yv = self.target(Xt), self.target(Xv)
        opt = torch.optim.Adam(self.pred.parameters(), lr=1e-3)
        best, best_state, bad = np.inf, None, 0
        for _ in range(cfg.epochs):
            self.pred.train()
            order = torch.randperm(len(Xt), generator=g).to(dev)
            for i in range(0, len(Xt), 512):
                b = order[i:i + 512]
                loss = ((self.pred(Xt[b]) - Yt[b]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.pred.eval()
            with torch.no_grad():
                v = float(((self.pred(Xv) - Yv) ** 2).mean())
            if v < best - 1e-6:
                best, bad = v, 0
                best_state = {k: t.detach().clone() for k, t in self.pred.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
        self.pred.load_state_dict(best_state)
        self.dev = dev

    def __call__(self, ep) -> np.ndarray:
        Q = self.embed(ep)
        if self.cfg.kind == "mahalanobis":
            D = Q.astype(np.float64) - self.mu
            return np.sqrt(np.maximum(((D @ self.P) * D).sum(1), 0))
        import torch

        with torch.no_grad():
            q = torch.from_numpy(Q).to(self.dev)
            return ((self.pred(q) - self.target(q)) ** 2).mean(1).cpu().numpy().astype(np.float64)


class Ensemble:
    """Online-safe calibration: the memory episodes are split into two halves; each member is built on one half and
    scores the other, and the mean / std of those held-out scores standardize the member's scores on new queries
    (members built on the full memory). Nothing about the evaluated episodes is used."""

    def __init__(self, cfg: EnsembleConfig, memory_eps):
        order = np.random.default_rng(cfg.seed).permutation(len(memory_eps))
        halves = [[memory_eps[i] for i in order[::2]], [memory_eps[i] for i in order[1::2]]]
        usable = all(_has_both_labels(h) for h in halves)
        self.members, self.stats = [], []
        for m in cfg.members:
            held = []
            if usable:
                for a, b in ((0, 1), (1, 0)):
                    member = make(m, halves[a])
                    held += [member(e) for e in halves[b]]
            s = np.concatenate(held) if held else np.zeros(1)
            self.stats.append((float(s.mean()), float(s.std()) or 1.0))
            self.members.append(make(m, memory_eps))

    def __call__(self, ep) -> np.ndarray:
        z = [(m(ep) - mu) / sd for m, (mu, sd) in zip(self.members, self.stats)]
        return np.average(z, 0, weights=np.ones(len(z)))


def _has_both_labels(eps) -> bool:
    return any(not e.success for e in eps) and any(e.success or len(e.spans) for e in eps)


def make(cfg, memory_eps):
    """The scorer of a config, built on one task's memory episodes: scorer(episode) -> per-window scores."""
    kind = {RetrievalConfig: RetrievalScore, ClassifierConfig: Classifier, OneClassConfig: OneClass,
            EnsembleConfig: Ensemble}[type(cfg)]
    return kind(cfg, memory_eps)
