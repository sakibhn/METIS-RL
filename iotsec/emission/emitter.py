# PARKED - not part of the thesis draft (Ch. 3-4). Kept for later decisions; NOT used by METIS-RL.ipynb or
# iotsec/experiments/thesis_pipeline.py. See docs/SCOPE.md.
"""Emission model (CLAUDE.md §6): hidden SIR state -> observable flows.

Each step every node emits ~Poisson(lambda_v) flows, lambda_v scaled by the node's real out-volume.
- S/R nodes: all flows sampled from the BoT-IoT *normal* pool, destinations ~ out-edges weighted by F_uv.
- I nodes  : rate x attack_rate_mult; a fraction attack_fraction of flows from the *attack* pool, the rest
             normal (bots keep doing their normal job); a fraction scan_prob go to random hosts (scanning).
BoT-IoT has no device-to-device spread: labels only seed the epidemic, propagation itself is simulated.
The per-flow `is_attack` flag stays hidden (used only for ground-truth metrics such as collateral).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.schema import FLOW_FEATS
from ..graph.build import HostGraph

# derived per-flow feature columns used by Tier 0 / edge features
_LOG_COLS = ["bytes", "pkts", "dur", "rate"]


def pool_matrix(pool: pd.DataFrame, scan_ports) -> np.ndarray:
    """(n, 8): log1p bytes, pkts, dur, rate | is_scan_port | proto tcp, udp, other | dport (raw, last col)"""
    if len(pool) == 0:
        return np.zeros((0, 9), dtype=np.float32)
    cols = [np.log1p(np.clip(pool[c].to_numpy(np.float64), 0, None)) for c in _LOG_COLS]
    dport = pool["dport"].to_numpy(np.int64)
    pc = pool["proto_code"].to_numpy(np.int64)
    cols += [np.isin(dport, scan_ports).astype(float), (pc == 0).astype(float), (pc == 1).astype(float),
             (pc >= 2).astype(float), dport.astype(float)]
    return np.stack(cols, 1).astype(np.float32)


@dataclass
class Flows:
    src: np.ndarray
    dst: np.ndarray
    eid: np.ndarray        # graph edge id, -1 if (src,dst) is not an edge of the host graph (scan)
    is_attack: np.ndarray  # hidden ground truth
    feat: np.ndarray       # (F, 9) pool_matrix rows
    t2_flag: np.ndarray    # Tier-2 (deep inspection) verdict per flow, out-of-fold predictions


class Emitter:
    def __init__(self, g: HostGraph, pool_attack: pd.DataFrame, pool_normal: pd.DataFrame, cfg: dict):
        ec = cfg["emission"]
        self.g, self.cfg = g, ec
        scan_ports = list(cfg["data"]["scan_ports"])
        self.A = pool_matrix(pool_attack, scan_ports)
        self.B = pool_matrix(pool_normal, scan_ports)
        if len(self.A) == 0 or len(self.B) == 0:
            raise ValueError("emission needs both attack and normal flows in the pools")
        out_f = np.bincount(g.src, weights=g.flows, minlength=g.n)
        lo = np.log1p(out_f)
        scale = lo[lo > 0].mean() if (lo > 0).any() else 1.0
        self.rate = np.clip(ec["base_rate"] * lo / scale, ec["min_rate"], ec["max_rate"])
        self.out_deg = np.bincount(g.src, minlength=g.n)
        self.rate[self.out_deg == 0] = 0.0   # pure sinks emit nothing while healthy
        # edges are sorted by src -> per-node contiguous ranges for weighted destination sampling
        assert np.all(np.diff(g.src) >= 0), "edges must be sorted by src"
        self.start = np.searchsorted(g.src, np.arange(g.n), side="left")
        self.cumF = np.cumsum(g.flows)
        self.cum_before = np.concatenate([[0.0], self.cumF])[self.start]
        self.outF = out_f
        self.keys = g.src * g.n + g.dst      # sorted (edges sorted by src, then dst)
        self.t2A = np.ones(len(self.A), bool)    # replaced by set_tier2(); default = perfect inspection
        self.t2B = np.zeros(len(self.B), bool)

    def set_tier2(self, flag_attack_pool: np.ndarray, flag_normal_pool: np.ndarray) -> None:
        self.t2A, self.t2B = flag_attack_pool.astype(bool), flag_normal_pool.astype(bool)

    def edge_id(self, s: np.ndarray, d: np.ndarray) -> np.ndarray:
        key = s * self.g.n + d
        pos = np.searchsorted(self.keys, key)
        pos = np.clip(pos, 0, len(self.keys) - 1)
        return np.where(self.keys[pos] == key, pos, -1)

    def emit(self, state: np.ndarray, rng: np.random.Generator) -> Flows:
        ec = self.cfg
        inf = state == 1
        lam = self.rate.copy()
        lam[inf] = np.maximum(lam[inf], ec["min_rate"]) * ec["attack_rate_mult"]
        counts = rng.poisson(lam)
        src = np.repeat(np.arange(self.g.n), counts)
        F = len(src)
        if F == 0:
            z = np.zeros(0, np.int64)
            return Flows(z, z, z, np.zeros(0, bool), np.zeros((0, self.A.shape[1]), np.float32), np.zeros(0, bool))
        src_inf = inf[src]
        is_attack = src_inf & (rng.random(F) < ec["attack_fraction"])
        scan = src_inf & ((rng.random(F) < ec["scan_prob"]) | (self.out_deg[src] == 0))
        # weighted out-edge choice
        has_out = self.out_deg[src] > 0
        u = rng.random(F)
        target = self.cum_before[src] + u * self.outF[src]
        eid = np.searchsorted(self.cumF, target, side="right")
        eid = np.clip(eid, self.start[src], self.start[src] + np.maximum(self.out_deg[src], 1) - 1)
        dst = np.where(has_out, self.g.dst[np.clip(eid, 0, self.g.m - 1)], 0)
        # scanning: random host (not self)
        rnd = rng.integers(0, self.g.n - 1, size=F)
        rnd = rnd + (rnd >= src)
        dst = np.where(scan, rnd, dst)
        eid = np.where(scan, self.edge_id(src, dst), np.where(has_out, eid, -1))
        ra = rng.integers(0, len(self.A), F)
        rb = rng.integers(0, len(self.B), F)
        feat = np.where(is_attack[:, None], self.A[ra], self.B[rb])
        t2 = np.where(is_attack, self.t2A[ra], self.t2B[rb])
        return Flows(src, dst, eid.astype(np.int64), is_attack, feat, t2)
