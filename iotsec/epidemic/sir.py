# PARKED - not part of the thesis draft (Ch. 3-4). Kept for later decisions; NOT used by METIS-RL.ipynb or
# iotsec/experiments/thesis_pipeline.py. See docs/SCOPE.md.
"""Global discrete-time stochastic SIR/SIS on the directed flow-weighted host graph (Sec 3.4, CLAUDE.md §5).

- per-edge infection prob   p_uv = 1 - exp(-beta * w_uv),  w_uv = ln(1+F_uv) / ln(1+F_max)
  (Pastor-Satorras et al. 2015, Eq. 59; weighted networks Sec VII.B.3; normalisation from thesis Sec 3.4.2)
- actions scale it          p'_uv,t = p_uv * m_uv,t   (m from the responses currently in force)
- recovery prob gamma per step (SIR: I->R, SIS: I->S)
- directed threshold        T_c = <k_in> / <k_in k_out>         (same paper, Eq. 73)
- transmissibility          T_uv = p_uv / (1 - (1-p_uv)(1-gamma))
- beta=auto: choose beta so that mean_e T_uv = t_mult * T_c  (no fitting to data)
Synchronous update from the start-of-step state; if several infected sources hit one target, one source is
chosen uniformly among the successful ones and recorded (needed for boundary-edge labels).
mode=cluster_isolated drops cut edges from the epidemic (old per-cluster baseline only).
"""
from __future__ import annotations

import numpy as np

from ..graph.build import HostGraph
from ..graph.partition import Partition

S, I, R = 0, 1, 2


def edge_weights(g: HostGraph) -> np.ndarray:
    fmax = max(float(g.flows.max()), 1.0)
    return np.log1p(g.flows) / np.log1p(fmax)


def directed_threshold(g: HostGraph) -> float:
    k_in = np.bincount(g.dst, minlength=g.n).astype(float)
    k_out = np.bincount(g.src, minlength=g.n).astype(float)
    denom = (k_in * k_out).mean()
    return float(k_in.mean() / denom) if denom > 0 else 1.0


def transmissibility(p: np.ndarray, gamma: float) -> np.ndarray:
    return p / (1.0 - (1.0 - p) * (1.0 - gamma))


def solve_beta(w: np.ndarray, gamma: float, target_T: float) -> tuple[float, float]:
    """Bisection on beta so that mean T_uv == target_T. Returns (beta, achieved mean T)."""
    def meanT(b):
        return float(transmissibility(1 - np.exp(-b * w), gamma).mean())
    hi_T = meanT(1e3)
    if target_T >= hi_T:
        return 1e3, hi_T
    lo, hi = 0.0, 1.0
    while meanT(hi) < target_T:
        hi *= 2
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if meanT(mid) < target_T else (lo, mid)
    return hi, meanT(hi)


class Epidemic:
    def __init__(self, g: HostGraph, P: Partition, cfg: dict):
        ec = cfg["epidemic"]
        self.g, self.P = g, P
        self.src, self.dst = g.src, g.dst
        self.gamma = float(ec["gamma"])
        self.model = ec["model"].upper()
        self.w = edge_weights(g)
        self.T_c = directed_threshold(g)
        if ec["beta"] == "auto":
            self.beta, self.mean_T = solve_beta(self.w, self.gamma, float(ec["t_mult"]) * self.T_c)
        else:
            self.beta = float(ec["beta"])
            self.mean_T = float(transmissibility(1 - np.exp(-self.beta * self.w), self.gamma).mean())
        self.p = 1.0 - np.exp(-self.beta * self.w)
        self.cut = P.part[self.src] != P.part[self.dst]
        self.base = np.ones(g.m)
        if ec["mode"] == "cluster_isolated":
            self.base[self.cut] = 0.0
        self.attack_out = np.bincount(g.src, weights=g.attack_flows, minlength=g.n)
        self.out_deg = np.bincount(g.src, minlength=g.n)
        self.state = np.zeros(g.n, dtype=np.int8)

    def info(self) -> dict:
        return {"beta": self.beta, "gamma": self.gamma, "T_c": self.T_c, "mean_T": self.mean_T,
                "T_over_Tc": self.mean_T / self.T_c if self.T_c > 0 else np.nan,
                "p_mean": float(self.p.mean()), "p_max": float(self.p.max()), "model": self.model}

    # ------------------------------------------------------------ seeds (Sec 3.4.1, global version)
    def pick_seeds(self, strategy: str, n_seeds: int, rng: np.random.Generator) -> np.ndarray:
        if strategy == "mixed":
            strategy = ["attack_flow", "out_degree", "random"][int(rng.integers(3))]
        ids = np.arange(self.g.n)
        if strategy == "attack_flow" and self.attack_out.max() <= 0:
            strategy = "out_degree"
        if strategy == "attack_flow":
            order = np.lexsort((ids, -self.attack_out))   # ties -> lowest global id
        elif strategy == "out_degree":
            order = np.lexsort((ids, -self.out_deg))
        elif strategy == "random":
            cand = ids[self.out_deg > 0]
            return np.sort(rng.choice(cand, size=min(n_seeds, len(cand)), replace=False))
        else:
            raise ValueError(strategy)
        return order[:n_seeds]

    def reset(self, seeds: np.ndarray | None = None) -> np.ndarray:
        self.state[:] = S
        if seeds is not None and len(seeds):
            self.state[seeds] = I
        return self.state.copy()

    # ------------------------------------------------------------ one synchronous step
    def step(self, rng: np.random.Generator, edge_mult: np.ndarray | None = None) -> dict:
        st = self.state
        inf = st == I
        active = inf[self.src] & (st[self.dst] == S)
        eids = np.flatnonzero(active)
        p = self.p[eids] * self.base[eids]
        if edge_mult is not None:
            p = p * edge_mult[eids]
        hit = eids[rng.random(len(eids)) < p]
        if len(hit):
            hit = hit[rng.permutation(len(hit))]                 # random source among successful ones
            _, first = np.unique(self.dst[hit], return_index=True)
            hit = hit[first]
        rec = np.flatnonzero(inf & (rng.random(self.g.n) < self.gamma))
        st[rec] = R if self.model == "SIR" else S
        st[self.dst[hit]] = I
        return {"inf_eid": hit, "inf_src": self.src[hit], "inf_dst": self.dst[hit],
                "inf_cross": self.cut[hit], "recovered": rec}
