# PARKED - not part of the thesis draft (Ch. 3-4). Kept for later decisions; NOT used by METIS-RL.ipynb or
# iotsec/experiments/thesis_pipeline.py. See docs/SCOPE.md.
"""Network simulator: global epidemic + emission + Tier 0 + response rules.

Timeline of one decision step t (used by the Gym env and by training-data generation):
  1. flows_t = emit(s_t); Tier 0 observes them            -> what gateways see at t
  2. responses chosen at t are applied as edge multipliers m_t
  3. collateral_t = benign flows of step t hit by m_t      (ground truth metric, hidden from agent)
  4. SIR step with p_uv * m_uv,t                            -> s_{t+1}, infection sources logged
Warm-up: `warmup_steps` all-susceptible windows before the seed is infected (Tier-0 baselines, normal profiles).

Response rules (CLAUDE.md §4):
  device: restrict-to-normal (m=0 on out-edges not in the device's normal profile), rate-limit (out m=rho),
          isolate (in+out m=0);  boundary edge: rate-limit (m=rho), block (m=0).
"""
from __future__ import annotations

import numpy as np

from ..detect.tier0 import Tier0
from ..emission.emitter import Emitter, Flows
from ..epidemic.sir import Epidemic, I, S
from ..graph.build import HostGraph
from ..graph.partition import Partition

# device response codes
D_ALLOW, D_RESTRICT, D_RATE, D_ISOLATE = 0, 1, 2, 3
# edge response codes
E_ALLOW, E_RATE, E_BLOCK = 0, 1, 2


class NetworkSim:
    def __init__(self, g: HostGraph, P: Partition, pools: dict, cfg: dict):
        self.g, self.P, self.cfg = g, P, cfg
        self.epi = Epidemic(g, P, cfg)
        self.emitter = Emitter(g, pools["pool_attack"], pools["pool_normal"], cfg)
        self.tier0 = Tier0(g.n, g.m, cfg)
        self.rho = float(cfg["env"]["rho"])
        self.T = int(cfg["epidemic"]["steps"])
        self.warmup = int(cfg["epidemic"]["warmup_steps"])
        self.boundary = np.flatnonzero(self.epi.cut)
        self.dev_resp = np.zeros(g.n, dtype=np.int8)
        self.edge_resp = np.zeros(g.m, dtype=np.int8)

    # ------------------------------------------------------------------ episode control
    def reset(self, rng: np.random.Generator, seed_strategy: str | None = None, seeds=None):
        ec = self.cfg["epidemic"]
        self.epi.reset(None)
        self.tier0.reset()
        self.dev_resp[:] = D_ALLOW
        self.edge_resp[:] = E_ALLOW
        for _ in range(self.warmup):
            self.tier0.observe(self.emitter.emit(self.epi.state, rng), warmup=True)
        if seeds is None:
            seeds = self.epi.pick_seeds(seed_strategy or ec["seed_strategy"], int(ec["n_seeds"]), rng)
        self.seeds = np.asarray(seeds)
        self.epi.reset(self.seeds)
        self.t = 0
        self.ever_infected = self.epi.state == I
        self.parts_reached = set(self.P.part[self.seeds].tolist())
        self.first_cross_t = None
        self.flows = self.emitter.emit(self.epi.state, rng)
        self.tier0.observe(self.flows, warmup=False)
        return self.epi.state.copy()

    @property
    def state(self) -> np.ndarray:
        return self.epi.state

    # ------------------------------------------------------------------ responses -> multipliers
    def multipliers(self):
        """-> (m_total, m_dev_out, m_dev_in, m_edge), each (E,)."""
        g = self.g
        out_rule = self.dev_resp[g.src]
        m_out = np.ones(g.m)
        m_out[out_rule == D_RATE] = self.rho
        m_out[(out_rule == D_RESTRICT) & ~self.tier0.known_edge] = 0.0
        m_out[out_rule == D_ISOLATE] = 0.0
        m_in = np.where(self.dev_resp[g.dst] == D_ISOLATE, 0.0, 1.0)
        m_edge = np.ones(g.m)
        m_edge[self.edge_resp == E_RATE] = self.rho
        m_edge[self.edge_resp == E_BLOCK] = 0.0
        return m_out * m_in * m_edge, m_out, m_in, m_edge

    def collateral(self, fl: Flows, m_total, m_out, m_in, m_edge):
        """Benign flows restricted this window: global total and per-item attribution."""
        g = self.g
        ok = (~fl.is_attack) & (fl.eid >= 0)
        e = fl.eid[ok]
        total = float((1 - m_total[e]).sum())
        dev = np.bincount(g.src[e], weights=1 - m_out[e], minlength=g.n) + \
            np.bincount(g.dst[e], weights=1 - m_in[e], minlength=g.n)
        edge = np.bincount(e, weights=1 - m_edge[e], minlength=g.m)
        # scanning/benign flows to non-edges of isolated sources are dropped too
        n_benign = int(ok.sum())
        return total, dev, edge, n_benign

    # ------------------------------------------------------------------ advance one step
    def step(self, rng: np.random.Generator) -> dict:
        m_total, m_out, m_in, m_edge = self.multipliers()
        coll_total, coll_dev, coll_edge, n_benign = self.collateral(self.flows, m_total, m_out, m_in, m_edge)
        prev_state = self.epi.state.copy()
        ev = self.epi.step(rng, m_total)
        self.t += 1
        newly = ev["inf_dst"]
        self.ever_infected[newly] = True
        if ev["inf_cross"].any():
            self.parts_reached.update(self.P.part[newly].tolist())
            if self.first_cross_t is None:
                self.first_cross_t = self.t
        ev.update({"prev_state": prev_state, "collateral": coll_total, "collateral_dev": coll_dev,
                   "collateral_edge": coll_edge, "n_benign": n_benign, "m_total": m_total})
        self.flows = self.emitter.emit(self.epi.state, rng)
        self.tier0.observe(self.flows, warmup=False)
        return ev

    @property
    def done(self) -> bool:
        return self.t >= self.T
