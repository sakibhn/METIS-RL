# PARKED - not part of the thesis draft (Ch. 3-4). Kept for later decisions; NOT used by METIS-RL.ipynb or
# iotsec/experiments/thesis_pipeline.py. See docs/SCOPE.md.
"""Tier 0: always-on per-device "pattern of life" + small online anomaly score (Kitsune-style, simplified).

Per node and step (from the flows it emitted in this window):
  0 log1p #flows        1 log1p fan-out (distinct dst)   2 log1p distinct dst ports
  3 share to new dsts    4 share to scan/telnet ports      5-8 mean log1p bytes / pkts / dur / rate
  9 share tcp            10 share udp                      11 share other protocols
Decaying window = EWMA(alpha). Baseline mean/var per node learned during the warm-up (all-susceptible)
steps; anomaly score = mean_f clip(|ewma_f - mu_f| / sd_f, 0, z_clip).
The warm-up also records each device's normal profile (destinations seen) for restrict-to-normal.

Edge traffic features e_uv,t (for boundary edges, CLAUDE.md §7):
  log1p flows | mean log1p bytes | mean log1p pkts | share scan ports | log mean packet size |
  share tcp | share udp | flow-count z-score vs the edge's own EWMA history
"""
from __future__ import annotations

import numpy as np

from ..emission.emitter import Flows

N_OBS = 12
N_EDGE_FEAT = 8


def _group_mean(idx, vals, n):
    cnt = np.bincount(idx, minlength=n).astype(np.float64)
    out = np.zeros((n, vals.shape[1]))
    for j in range(vals.shape[1]):
        out[:, j] = np.bincount(idx, weights=vals[:, j], minlength=n)
    return out / np.maximum(cnt, 1)[:, None], cnt


class Tier0:
    def __init__(self, n_nodes: int, n_edges: int, cfg: dict):
        self.n, self.m = n_nodes, n_edges
        self.alpha = float(cfg["tier0"]["ewma_alpha"])
        self.zclip = float(cfg["tier0"]["z_clip"])
        self.reset()

    def reset(self):
        n, m = self.n, self.m
        self.ewma = np.zeros((n, N_OBS))
        self.mu = np.zeros((n, N_OBS))
        self.m2 = np.zeros((n, N_OBS))
        self.k = 0
        self.known_edge = np.zeros(m, dtype=bool)   # normal profile: edges seen during warm-up
        self.edge_mu = np.zeros(m)
        self.edge_var = np.ones(m)
        self.score = np.zeros(n)
        self.obs = np.zeros((n, N_OBS))
        self.edge_feat = np.zeros((m, N_EDGE_FEAT))

    # ------------------------------------------------------------------ per-window observation
    def observe(self, fl: Flows, warmup: bool) -> None:
        n = self.n
        obs = np.zeros((n, N_OBS))
        if len(fl.src):
            cnt = np.bincount(fl.src, minlength=n).astype(float)
            obs[:, 0] = np.log1p(cnt)
            pairs = np.unique(fl.src * n + fl.dst)
            obs[:, 1] = np.log1p(np.bincount(pairs // n, minlength=n))
            dp = fl.feat[:, 8].astype(np.int64)
            pp = np.unique(np.stack([fl.src, dp], 1), axis=0)
            obs[:, 2] = np.log1p(np.bincount(pp[:, 0], minlength=n))
            new = (fl.eid < 0) | ~self.known_edge[np.clip(fl.eid, 0, self.m - 1)]
            if warmup:
                new = np.zeros_like(new)
            vals = np.column_stack([new.astype(float), fl.feat[:, 4], fl.feat[:, 0], fl.feat[:, 1],
                                    fl.feat[:, 2], fl.feat[:, 3], fl.feat[:, 5], fl.feat[:, 6], fl.feat[:, 7]])
            mean, _ = _group_mean(fl.src, vals, n)
            obs[:, 3:12] = mean
            if warmup:
                self.known_edge[fl.eid[fl.eid >= 0]] = True
        self.obs = obs
        self.ewma = obs if self.k == 0 and warmup else self.alpha * obs + (1 - self.alpha) * self.ewma
        if warmup:  # Welford update of per-node baseline
            self.k += 1
            d = self.ewma - self.mu
            self.mu += d / self.k
            self.m2 += d * (self.ewma - self.mu)
        sd = np.sqrt(self.m2 / max(self.k - 1, 1)) + 0.1 * np.abs(self.mu) + 0.05
        z = np.clip(np.abs(self.ewma - self.mu) / sd, 0, self.zclip)
        self.score = z.mean(1) / self.zclip            # in [0,1]
        self._edge_features(fl, warmup)

    def _edge_features(self, fl: Flows, warmup: bool) -> None:
        m = self.m
        ef = np.zeros((m, N_EDGE_FEAT))
        ok = fl.eid >= 0
        if ok.any():
            e = fl.eid[ok]
            f = fl.feat[ok]
            mean, cnt = _group_mean(e, np.column_stack([f[:, 0], f[:, 1], f[:, 4], f[:, 0] - f[:, 1],
                                                        f[:, 5], f[:, 6]]), m)
            ef[:, 0] = np.log1p(cnt)
            ef[:, 1:7] = mean
        x = ef[:, 0]
        ef[:, 7] = np.clip((x - self.edge_mu) / (np.sqrt(self.edge_var) + 0.5), -10, 10)
        a = self.alpha
        if warmup:
            d = x - self.edge_mu
            self.edge_mu += a * d
            self.edge_var = (1 - a) * (self.edge_var + a * d * d)
        self.edge_feat = ef

    def features(self) -> np.ndarray:
        """(N, 13) = ewma obs + anomaly score; input to Tier 1 and to the agent."""
        return np.column_stack([self.ewma, self.score]).astype(np.float32)
