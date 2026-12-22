# PARKED - not part of the thesis draft (Ch. 3-4). Kept for later decisions; NOT used by METIS-RL.ipynb or
# iotsec/experiments/thesis_pipeline.py. See docs/SCOPE.md.
"""Baseline policies (CLAUDE.md §11). All act through the same env interface and the same budget
(except the upper bounds, which are run with ignore_budget=True by the evaluator).

Each policy: act(env, obs, info) -> {"act": (n_items,), "prio": (n_items,)}.
Priorities: responses to confirmed/believed infections first (10+), then information gathering.
"""
from __future__ import annotations

import numpy as np

from ..env.gym_env import INFO, ISOLATE, KEEP, RELEASE, RESTRICT
from ..env.simulator import D_ALLOW, D_ISOLATE, D_RESTRICT, E_ALLOW, E_BLOCK

UPPER_BOUNDS = {"full_inspection", "centralised_gnn", "oracle"}


class Policy:
    name = "base"

    def __init__(self, thr: dict | None = None):
        self.thr = {"belief": 0.5, "tier0": 0.3, "risk": 0.5, **(thr or {})}

    def reset(self, env):
        pass

    def act(self, env, obs, info):
        raise NotImplementedError

    @staticmethod
    def blank(env):
        return np.zeros(env.n_items, np.int64), np.zeros(env.n_items)


def _run_all_partitions(env, act, prio, base=1.0):
    """Run Tier 1 on partitions, highest mean Tier-0 score first."""
    s = env.sim.tier0.score
    pm = np.bincount(env.P.part, weights=s, minlength=env.K) / env.n_g
    idx = env.N + env.B + np.arange(env.K)
    act[idx] = INFO
    prio[idx] = base + pm


def _isolate_by_belief(env, act, prio, thr, release=True):
    dr = env.sim.dev_resp
    fresh = env.belief_age < 2
    hit = np.flatnonzero(fresh & (env.belief > thr) & (dr != D_ISOLATE))
    act[hit] = ISOLATE
    prio[hit] = 10 + env.belief[hit]
    if release:
        ok = np.flatnonzero(fresh & (env.belief < thr / 2) & (dr == D_ISOLATE))
        act[ok] = RELEASE
        prio[ok] = 5


class NoResponse(Policy):
    name = "no_response"

    def act(self, env, obs, info):
        a, p = self.blank(env)
        return {"act": a, "prio": p}


class Oracle(Policy):
    """True states: isolate infected devices, release recovered ones."""
    name = "oracle"

    def act(self, env, obs, info):
        a, p = self.blank(env)
        st, dr = env.sim.state, env.sim.dev_resp
        hit = np.flatnonzero((st == 1) & (dr != D_ISOLATE))
        a[hit], p[hit] = ISOLATE, 10
        rel = np.flatnonzero((st != 1) & (dr == D_ISOLATE))
        a[rel], p[rel] = RELEASE, 5
        return {"act": a, "prio": p}


class FullInspection(Policy):
    """No budget: Tier-2 inspect every device every step, isolate on a positive verdict, release on clean."""
    name = "full_inspection"

    def act(self, env, obs, info):
        a, p = self.blank(env)
        dr = env.sim.dev_resp
        fresh = env.rev & (env.rev_age < 2)
        bad = fresh & (env.rev_flag > 0)
        a[:env.N] = INFO
        p[:env.N] = 1
        hit = np.flatnonzero(bad & (dr != D_ISOLATE))
        a[hit], p[hit] = ISOLATE, 10
        rel = np.flatnonzero(fresh & (env.rev_flag == 0) & (dr == D_ISOLATE))
        a[rel], p[rel] = RELEASE, 5
        return {"act": a, "prio": p}


class TopKTier0(Policy):
    """Inspect devices in descending Tier-0 score while budget lasts; isolate confirmed ones."""
    name = "topk_tier0"

    def act(self, env, obs, info):
        a, p = self.blank(env)
        dr = env.sim.dev_resp
        s = env.sim.tier0.score
        a[:env.N] = INFO
        p[:env.N] = s
        fresh = env.rev & (env.rev_age < 2)
        hit = np.flatnonzero(fresh & (env.rev_flag > 0) & (dr != D_ISOLATE))
        a[hit], p[hit] = ISOLATE, 10
        rel = np.flatnonzero(fresh & (env.rev_flag == 0) & (dr == D_ISOLATE))
        a[rel], p[rel] = RELEASE, 5
        return {"act": a, "prio": p}


class DarktraceRule(Policy):
    """Tier-0 anomaly above threshold -> restrict-to-normal; back below half -> release."""
    name = "darktrace_rule"

    def act(self, env, obs, info):
        a, p = self.blank(env)
        s, dr = env.sim.tier0.score, env.sim.dev_resp
        thr = self.thr["tier0"]
        hit = np.flatnonzero((s > thr) & (dr == D_ALLOW))
        a[hit], p[hit] = RESTRICT, 10 + s[hit]
        rel = np.flatnonzero((s < thr / 2) & (dr == D_RESTRICT))
        a[rel], p[rel] = RELEASE, 5
        return {"act": a, "prio": p}


class PartitionLocal(Policy):
    """Run Tier 1 in every partition (budget permitting), isolate devices with belief > tau. No boundary logic."""
    name = "partition_local"

    def act(self, env, obs, info):
        a, p = self.blank(env)
        _run_all_partitions(env, a, p)
        _isolate_by_belief(env, a, p, self.thr["belief"])
        return {"act": a, "prio": p}


class _BoundaryRule(Policy):
    def edge_score(self, env):
        raise NotImplementedError

    def act(self, env, obs, info):
        a, p = self.blank(env)
        _run_all_partitions(env, a, p)
        if env.B:
            N, B = env.N, env.B
            er = env.sim.edge_resp[env.beids]
            sc, need_query = self.edge_score(env)
            ei = N + np.arange(B)
            if need_query is not None:
                q = need_query & (er == E_ALLOW)
                a[ei[q]], p[ei[q]] = INFO, 2 + env.belief[env.g.src[env.beids[q]]]
            blk = (sc > self.thr[self.key]) & (er != E_BLOCK)
            a[ei[blk]], p[ei[blk]] = ISOLATE, 10 + sc[blk]
            rel = (sc < self.thr[self.key] / 2) & (er == E_BLOCK)
            a[ei[rel]], p[ei[rel]] = RELEASE, 5
        return {"act": a, "prio": p}


class SourceOnly(_BoundaryRule):
    """Block a boundary edge if the source belief b_u > tau."""
    name, key = "source_only", "belief"

    def edge_score(self, env):
        return env.belief[env.g.src[env.beids]], None


class FusionRule(_BoundaryRule):
    """Ask the neighbour for b_v when b_u is elevated; block if noisy-OR(b_u, b_v) > tau."""
    name, key = "fusion_rule", "belief"

    def edge_score(self, env):
        bu = env.belief[env.g.src[env.beids]]
        fused = 1 - (1 - bu) * (1 - np.where(env.view_age < 2, env.view_b, 0))
        return fused, bu > self.thr["belief"] / 2


class RiskMLPRule(_BoundaryRule):
    """Query neighbour for active edges with elevated b_u; block if P(suspicious)+P(propagation) > tau."""
    name, key = "risk_mlp", "risk"

    def edge_score(self, env):
        bu = env.belief[env.g.src[env.beids]]
        r = np.where(env.view_age[:, None] < 2, env.risk_p, 0)
        return r[:, 1] + r[:, 2], bu > self.thr["belief"] / 4


class BlockAllBoundary(Policy):
    name = "block_all_boundary"

    def act(self, env, obs, info):
        a, p = self.blank(env)
        er = env.sim.edge_resp[env.beids]
        idx = env.N + np.flatnonzero(er != E_BLOCK)
        a[idx], p[idx] = ISOLATE, 10
        return {"act": a, "prio": p}


class CentralisedGNN(Policy):
    """Upper bound: full-graph GraphSAGE every step (no partition view, no budget), isolate belief > tau."""
    name = "centralised_gnn"

    def act(self, env, obs, info):
        a, p = self.blank(env)
        b, h = env.central_beliefs()
        env.belief[:], env.emb[:], env.belief_age[:] = b, h, 0
        _isolate_by_belief(env, a, p, self.thr["belief"])
        return {"act": a, "prio": p}


REGISTRY = {c.name: c for c in [NoResponse, Oracle, FullInspection, TopKTier0, DarktraceRule, PartitionLocal,
                                SourceOnly, FusionRule, RiskMLPRule, BlockAllBoundary, CentralisedGNN]}
