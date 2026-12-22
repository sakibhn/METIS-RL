# PARKED - not part of the thesis draft (Ch. 3-4). Kept for later decisions; NOT used by METIS-RL.ipynb or
# iotsec/experiments/thesis_pipeline.py. See docs/SCOPE.md.
"""Gymnasium environment: budget-constrained detection + proportional response (CLAUDE.md §4, §8).

Items (one row each in the observation): devices [0,N) | boundary edges [N,N+B) | partitions [N+B,N+B+K).
Each item belongs to one gateway (device: its partition, boundary edge: partition of its source u,
partition item: itself). Per-item action ids:
    0 keep/wait | 1 info (device: Tier-2 inspect, edge: query neighbour gateway, partition: run Tier 1)
    2 restrict-to-normal (device) | 3 rate-limit (device, edge) | 4 isolate/block (device, edge) | 5 release
Action = {"act": (n_items,) ints, "prio": (n_items,) floats}. The env applies non-keep actions greedily by
priority per gateway while the measured CPU-ms budget lasts; the rest become keep (hard budget, rule 4).
Info actions take effect at the next observation. Responses change SIR transmission (rule 3).

Reward: the raw global reward is always reported (rule 8). For per-item value learning the env also
returns a decomposition: infections are charged to the source device and, if they crossed a cut edge,
to that boundary edge; collateral and cost to the item that caused them; partitions get their devices' sum.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..detect.boundary import N_Q, structural_features
from ..detect.tier0 import N_EDGE_FEAT
from ..profiling.costs import tier1_cost
from .simulator import D_ALLOW, D_ISOLATE, D_RATE, D_RESTRICT, E_ALLOW, E_BLOCK, E_RATE, NetworkSim

N_ACT = 6
KEEP, INFO, RESTRICT, RATE, ISOLATE, RELEASE = range(6)
DEV, EDGE, PART = 0, 1, 2
D_COMMON = 5
D_DEV = 13 + 1 + 1 + 32 + 3 + 4 + 1 + 9 + 1 + 4      # 69
D_EDGE = N_EDGE_FEAT + N_Q + 4 + 3 + 3 + 1 + 1          # 24
D_PART = 9
OBS_DIM = D_COMMON + D_DEV + D_EDGE + D_PART
EMB = 32


class ContainmentEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, sim: NetworkSim, tier1_local, risk_mlp, cost_profile: dict, cfg: dict,
                 budget_frac: float | None = None, ignore_budget: bool = False, tier1_central=None,
                 seed_strategy: str | None = None):
        super().__init__()
        self.sim, self.t1, self.risk, self.prof, self.cfg = sim, tier1_local, risk_mlp, cost_profile, cfg
        self.t1c = tier1_central
        self.ignore_budget = ignore_budget
        self.seed_strategy = seed_strategy
        g, P = sim.g, sim.P
        self.g, self.P = g, P
        self.N, self.K = g.n, P.k
        self.beids = sim.boundary
        self.B = len(self.beids)
        self.n_items = self.N + self.B + self.K
        self.item_type = np.concatenate([np.full(self.N, DEV), np.full(self.B, EDGE), np.full(self.K, PART)])
        self.gateway = np.concatenate([P.part, P.part[g.src[self.beids]], np.arange(self.K)]).astype(np.int64)
        self.static = g.static_features()
        self.q = structural_features(g, P, self.beids)
        self.is_bnode = np.zeros(self.N, bool)
        self.is_bnode[g.src[self.beids]] = True
        self.is_bnode[g.dst[self.beids]] = True
        self.part_nodes = [np.flatnonzero(P.part == p) for p in range(self.K)]
        intra = ~sim.epi.cut
        self.part_edges = np.bincount(P.part[g.src[intra]], minlength=self.K)
        self.n_g = np.bincount(P.part, minlength=self.K)
        self.nb_g = np.bincount(P.part[g.src[self.beids]], minlength=self.K)
        # ---- measured costs (ms)
        pr = cost_profile
        self.c_t0 = pr["tier0_per_device_ms"]
        self.c_t1 = np.array([tier1_cost(pr, self.n_g[p], self.part_edges[p]) for p in range(self.K)])
        self.c_t2 = pr["tier2_per_device_ms"]
        self.c_bnd = pr["boundary_per_edge_ms"]
        self.c_rule = pr["response_rule_ms"]
        self.t2_share = float(cfg.get("tier2", {}).get("min_flag_share", 0.3))
        self.set_budget(cfg["env"]["budget_frac"] if budget_frac is None else budget_frac)
        rw = cfg["env"]["reward"]
        self.l_inf, self.cross_mult = float(rw["infection"]), float(rw["cross_mult"])
        self.l_col, self.l_cost, self.l_chg = float(rw["collateral"]), float(rw["cost"]), float(rw["change"])
        self.type_mask = np.array([[1, 1, 1, 1, 1, 1], [1, 1, 0, 1, 1, 1], [1, 1, 0, 0, 0, 0]], bool)
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.n_items, OBS_DIM), np.float32)
        self.action_space = spaces.Dict({"act": spaces.MultiDiscrete([N_ACT] * self.n_items),
                                         "prio": spaces.Box(-np.inf, np.inf, (self.n_items,), np.float32)})
        self.rng = np.random.default_rng(cfg["seed"])

    # ------------------------------------------------------------------ budget
    def set_budget(self, value: float) -> None:
        """env.budget_mode = frac: B_g = Tier0_g + value * full-analysis cost of gateway g
                          = ms  : B_g = value CPU-ms per window for every gateway (fixed hardware budget)
        `budget_frac` keeps the swept value in both modes (it is also an observation feature)."""
        self.budget_frac = float(value)
        full = self.c_t1 + self.n_g * self.c_t2 + self.nb_g * self.c_bnd
        self.full_cost = full
        tier0 = self.n_g * self.c_t0
        if self.cfg["env"].get("budget_mode", "frac") == "ms":
            self.budget_total = np.full(self.K, float(value))
            if (self.budget_total < tier0).any():
                print(f"[env] WARNING: budget {value} ms < always-on Tier-0 cost {tier0.max():.3f} ms")
        else:
            self.budget_total = tier0 + self.budget_frac * full                  # B_g
        self.budget_opt = np.maximum(self.budget_total - tier0, 0.0)            # after always-on Tier 0
        self.budget_obs = float(np.mean(self.budget_opt / np.maximum(full, 1e-9)))

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        strat = (options or {}).get("seed_strategy", self.seed_strategy)
        self.sim.reset(self.rng, strat)
        N, B = self.N, self.B
        self.t = 0
        self.belief = np.zeros(N)
        self.emb = np.zeros((N, EMB))
        self.belief_age = np.full(N, self.sim.T, float)
        self.rev = np.zeros(N, bool)
        self.rev_flag = np.zeros(N)
        self.rev_age = np.full(N, self.sim.T, float)
        self.dev_age = np.full(N, self.sim.T, float)
        self.view_b = np.zeros(B)
        self.view_h = np.zeros((B, EMB))
        self.view_age = np.full(B, self.sim.T, float)
        self.risk_p = np.zeros((B, 3))
        self.edge_age = np.full(B, self.sim.T, float)
        self.ep = {"infections": 0, "cross_infections": 0, "collateral": 0.0, "benign": 0, "cost_ms": 0.0,
                   "bytes": 0, "changes": 0, "last_inf_t": 0, "raw_return": 0.0, "actions": np.zeros(N_ACT, int)}
        return self._obs(), self._info()

    def _info(self):
        return {"mask": self.action_mask(), "gateway": self.gateway, "item_type": self.item_type}

    def action_mask(self) -> np.ndarray:
        m = self.type_mask[self.item_type].copy()
        dr = self.sim.dev_resp
        er = self.sim.edge_resp[self.beids]
        d = slice(0, self.N)
        e = slice(self.N, self.N + self.B)
        m[d, RESTRICT] &= dr != D_RESTRICT
        m[d, RATE] &= dr != D_RATE
        m[d, ISOLATE] &= dr != D_ISOLATE
        m[d, RELEASE] &= dr != D_ALLOW
        m[e, RATE] &= er != E_RATE
        m[e, ISOLATE] &= er != E_BLOCK
        m[e, RELEASE] &= er != E_ALLOW
        return m

    def item_cost(self, item: np.ndarray, act: np.ndarray) -> np.ndarray:
        c = np.full(len(item), self.c_rule)
        typ = self.item_type[item]
        info = act == INFO
        c[info & (typ == DEV)] = self.c_t2
        c[info & (typ == EDGE)] = self.c_bnd
        pi = info & (typ == PART)
        c[pi] = self.c_t1[item[pi] - self.N - self.B]
        c[act == KEEP] = 0.0
        return c

    def select(self, act: np.ndarray, prio: np.ndarray):
        """Greedy-by-priority under each gateway's budget. -> executed action array, cost per item."""
        act = np.asarray(act, dtype=np.int64).copy()
        mask = self.action_mask()
        act[~mask[np.arange(self.n_items), act]] = KEEP
        cand = np.flatnonzero(act != KEEP)
        cost = np.zeros(self.n_items)
        if len(cand) == 0:
            return act, cost
        c = self.item_cost(cand, act[cand])
        if self.ignore_budget:
            cost[cand] = c
            return act, cost
        order = np.argsort(-np.asarray(prio)[cand], kind="stable")
        left = self.budget_opt.copy()
        for j in order:
            i = cand[j]
            gw = self.gateway[i]
            if c[j] <= left[gw] + 1e-12:
                left[gw] -= c[j]
                cost[i] = c[j]
            else:
                act[i] = KEEP
        return act, cost

    def step(self, action):
        if isinstance(action, dict):
            act, prio = action["act"], action.get("prio")
        else:
            act, prio = action, None
        prio = np.zeros(self.n_items) if prio is None else np.asarray(prio, float)
        act, cost = self.select(act, prio)
        N, B = self.N, self.B
        sim = self.sim
        dev_items = np.arange(N)
        edge_items = np.arange(N, N + B)
        a_dev, a_edge, a_part = act[:N], act[N:N + B], act[N + B:]
        changed = np.zeros(self.n_items, bool)
        # ---- information actions (visible at next observation)
        for p in np.flatnonzero(a_part == INFO):
            nodes = self.part_nodes[p]
            b, h = self._run_tier1(nodes)
            self.belief[nodes], self.emb[nodes], self.belief_age[nodes] = b, h, 0
        insp = np.flatnonzero(a_dev == INFO)
        if len(insp):
            fl = sim.flows
            n_fl = np.bincount(fl.src, minlength=N)
            share = np.bincount(fl.src[fl.t2_flag], minlength=N) / np.maximum(n_fl, 1)
            flagged = (n_fl > 0) & (share >= self.t2_share)
            self.rev[insp], self.rev_flag[insp], self.rev_age[insp] = True, flagged[insp].astype(float), 0
        qe = np.flatnonzero(a_edge == INFO)
        n_msgs = 0
        if len(qe):
            v = self.g.dst[self.beids[qe]]
            self.view_b[qe], self.view_h[qe], self.view_age[qe] = self.belief[v], self.emb[v], self.belief_age[v]
            self.risk_p[qe] = self._risk(qe)
            n_msgs = len(qe)
        # ---- responses
        dr, er = sim.dev_resp, sim.edge_resp
        for code, resp in ((RESTRICT, D_RESTRICT), (RATE, D_RATE), (ISOLATE, D_ISOLATE), (RELEASE, D_ALLOW)):
            idx = np.flatnonzero(a_dev == code)
            dr[idx] = resp
            changed[idx] = True
        for code, resp in ((RATE, E_RATE), (ISOLATE, E_BLOCK), (RELEASE, E_ALLOW)):
            idx = np.flatnonzero(a_edge == code)
            er[self.beids[idx]] = resp
            changed[N + idx] = True
        self.dev_age[a_dev != KEEP] = -1
        self.edge_age[a_edge != KEEP] = -1
        # ---- advance the world
        ev = sim.step(self.rng)
        self.t = sim.t
        w = np.where(ev["inf_cross"], self.cross_mult, 1.0)
        inf_pen = self.l_inf * w
        # ---- raw global reward (rule 8)
        cost_sum = float(cost.sum())
        raw = -float(inf_pen.sum()) - self.l_col * ev["collateral"] - self.l_cost * cost_sum - self.l_chg * changed.sum()
        # ---- per-item decomposition (learning signal)
        r = np.zeros(self.n_items)
        r[:N] -= np.bincount(ev["inf_src"], weights=inf_pen, minlength=N)
        pos = np.searchsorted(self.beids, ev["inf_eid"])
        okb = ev["inf_cross"] & (pos < B)
        if okb.any():
            r[N:N + B] -= np.bincount(pos[okb], weights=inf_pen[okb], minlength=B)
        r[:N] -= self.l_col * ev["collateral_dev"]
        r[N:N + B] -= self.l_col * ev["collateral_edge"][self.beids]
        r -= self.l_cost * cost + self.l_chg * changed
        r[N + B:] += np.bincount(self.P.part, weights=r[:N], minlength=self.K)
        # ---- ages
        for arr in (self.belief_age, self.rev_age, self.dev_age, self.view_age, self.edge_age):
            arr += 1
        # ---- episode bookkeeping
        e = self.ep
        n_inf = len(ev["inf_dst"])
        e["infections"] += n_inf
        e["cross_infections"] += int(ev["inf_cross"].sum())
        e["collateral"] += ev["collateral"]
        e["benign"] += ev["n_benign"]
        e["cost_ms"] += cost_sum
        e["bytes"] += n_msgs * int(self.cfg["boundary"]["bytes_per_message"])
        e["changes"] += int(changed.sum())
        e["raw_return"] += raw
        e["actions"] += np.bincount(act, minlength=N_ACT)
        if n_inf:
            e["last_inf_t"] = self.t
        terminated = sim.done
        info = self._info()
        info.update({"item_reward": r, "raw_reward": raw, "executed": act, "cost": cost,
                     "new_infections": n_inf, "cross_infections": int(ev["inf_cross"].sum()),
                     "collateral": ev["collateral"]})
        if terminated:
            info["episode"] = self.episode_metrics()
        return self._obs(), raw, terminated, False, info

    def episode_metrics(self) -> dict:
        e, sim, T = self.ep, self.sim, self.sim.T
        return {
            "cross_infections": e["cross_infections"], "infections": e["infections"],
            "partitions_reached": len(sim.parts_reached),
            "time_to_first_cross": sim.first_cross_t if sim.first_cross_t is not None else T + 1,
            "final_infected_frac": float(sim.ever_infected.mean()),
            "time_to_contain": e["last_inf_t"],
            "benign_restricted_pct": 100.0 * e["collateral"] / max(e["benign"], 1),
            "bytes_per_step": e["bytes"] / T,
            "optional_cost_ms_per_step": e["cost_ms"] / T,
            "budget_ms_per_step": float(self.budget_total.sum()),
            "tier0_ms_per_step": float(self.N * self.c_t0),
            "raw_return": e["raw_return"], "changes": e["changes"],
            "action_counts": e["actions"].tolist(),
        }

    # ------------------------------------------------------------------ detectors
    def _x(self):
        return np.hstack([self.static, self.sim.tier0.features()])

    def _run_tier1(self, nodes):
        return self.t1.infer(self._x(), nodes)

    def central_beliefs(self):
        return self.t1c.infer(self._x())

    def _risk(self, qe: np.ndarray) -> np.ndarray:
        if self.risk is None:
            return np.zeros((len(qe), 3))
        be = self.beids[qe]
        u = self.g.src[be]
        z = np.column_stack([self.emb[u], self.belief[u], self.view_h[qe], self.view_b[qe],
                             self.sim.tier0.edge_feat[be], self.q[qe]]).astype(np.float32)
        return self.risk.proba(z)

    # ------------------------------------------------------------------ observation
    def _obs(self) -> np.ndarray:
        N, B, K, T = self.N, self.B, self.K, float(self.sim.T)
        sim = self.sim
        o = np.zeros((self.n_items, OBS_DIM), np.float32)
        o[np.arange(self.n_items), self.item_type] = 1.0
        o[:, 3] = self.t / T
        o[:, 4] = self.budget_obs
        t0 = sim.tier0.features()
        score = t0[:, -1]
        dr = sim.dev_resp
        responded = dr != D_ALLOW
        p_mean_score = np.bincount(self.P.part, weights=score, minlength=K) / self.n_g
        p_max_score = np.zeros(K)
        np.maximum.at(p_max_score, self.P.part, score)
        p_mean_b = np.bincount(self.P.part, weights=self.belief, minlength=K) / self.n_g
        p_resp = np.bincount(self.P.part, weights=responded, minlength=K) / self.n_g
        p_bage = np.bincount(self.P.part, weights=self.belief_age, minlength=K) / self.n_g
        p_rev_inf = np.bincount(self.P.part, weights=self.rev & (self.rev_flag > 0), minlength=K) / self.n_g
        # devices
        c = D_COMMON
        D = o[:N]
        D[:, c:c + 13] = t0
        c += 13
        D[:, c] = self.belief
        D[:, c + 1] = np.minimum(self.belief_age, T) / T
        c += 2
        D[:, c:c + EMB] = self.emb
        c += EMB
        D[:, c] = self.rev
        D[:, c + 1] = self.rev_flag
        D[:, c + 2] = np.minimum(self.rev_age, T) / T
        c += 3
        D[np.arange(N), c + dr] = 1.0
        c += 4
        D[:, c] = np.minimum(self.dev_age, T) / T
        c += 1
        D[:, c:c + 9] = self.static / 10.0
        c += 9
        D[:, c] = self.is_bnode
        c += 1
        pp = self.P.part
        D[:, c:c + 4] = np.column_stack([p_mean_score[pp], p_max_score[pp], p_mean_b[pp], p_resp[pp]])
        c += 4
        # boundary edges
        if B:
            E = o[N:N + B]
            be = self.beids
            u = self.g.src[be]
            E[:, c:c + N_EDGE_FEAT] = sim.tier0.edge_feat[be] / 5.0
            c2 = c + N_EDGE_FEAT
            E[:, c2:c2 + N_Q] = self.q
            c2 += N_Q
            E[:, c2] = self.belief[u]
            E[:, c2 + 1] = np.minimum(self.belief_age[u], T) / T
            E[:, c2 + 2] = self.view_b
            E[:, c2 + 3] = np.minimum(self.view_age, T) / T
            c2 += 4
            E[:, c2:c2 + 3] = self.risk_p
            c2 += 3
            E[np.arange(B), c2 + sim.edge_resp[be]] = 1.0
            c2 += 3
            E[:, c2] = np.minimum(self.edge_age, T) / T
            E[:, c2 + 1] = score[u]
        # partitions
        c3 = D_COMMON + D_DEV + D_EDGE
        Pp = o[N + B:]
        Pp[:, c3:c3 + D_PART] = np.column_stack([
            self.n_g / N, p_mean_score, p_max_score, p_mean_b, np.minimum(p_bage, T) / T, p_resp, p_rev_inf,
            np.log1p(self.nb_g) / 5.0, self.c_t1 / np.maximum(self.budget_opt, 1e-6)])
        np.clip(Pp[:, -1:], 0, 10, out=Pp[:, -1:])
        return o
