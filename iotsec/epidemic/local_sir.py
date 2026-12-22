"""Local SIR simulation per cluster — thesis Sec 3.4 (implemented as written).

- Each cluster runs its own simulation on its *intra-cluster* directed edges; inter-partition edges are
  not part of the local simulation (Sec 3.4.3).
- One seed node per cluster at t=0, all others susceptible (Sec 3.4.1). Seed strategies:
    attack_flow : node with the greatest intra-cluster attack flow; if none -> out_degree
    out_degree  : node with the greatest intra-cluster out-degree
    random      : random node with outgoing local edges (documented random seed)
  ties -> lowest global node id.
- Transmission probability (Sec 3.4.2):  p_uv = 1 - exp(-beta * ln(1+F_uv) / ln(1+F_max,c))
  with F_max,c the maximum intra-cluster edge flow of cluster c.
- Each step: transitions use the start-of-step states; S->I attempted on edges infected->susceptible;
  if several succeed for one target, ONE source is chosen at random with the simulation's generator;
  infected nodes recover with probability gamma; recovered nodes stay recovered; synchronous update.
- 20 steps; states logged for every node for t = 0..20 (also nodes without local edges).

Parameter note: the draft lost the Greek symbols in Sec 3.4.2 ("0.35 probability of remaining infected
(=0.35)", "0.20 probability of recovering (=0.20)"). We read them as beta = 0.35 and gamma = 0.20
(also the reading in CLAUDE.md §5). Confirm with the authors before final results.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..graph.build import HostGraph
from ..graph.partition import Partition

S, I, R = 0, 1, 2
STRATEGIES = ["attack_flow", "out_degree", "random"]


@dataclass
class Cluster:
    cid: int
    nodes: np.ndarray        # global ids
    src: np.ndarray          # global ids of intra-cluster edges
    dst: np.ndarray
    p: np.ndarray            # transmission probability per intra edge
    attack_out: np.ndarray   # per node (aligned with nodes): intra-cluster attack flows out
    out_deg: np.ndarray      # per node: intra-cluster out-degree


def build_clusters(g: HostGraph, P: Partition, beta: float) -> list[Cluster]:
    out = []
    intra = P.part[g.src] == P.part[g.dst]
    for c in range(P.k):
        nodes = np.flatnonzero(P.part == c)
        m = intra & (P.part[g.src] == c)
        F = g.flows[m]
        fmax = F.max() if len(F) else 1.0
        denom = np.log1p(fmax) if fmax > 0 else 1.0
        p = 1.0 - np.exp(-beta * np.log1p(F) / denom)
        pos = {v: i for i, v in enumerate(nodes)}
        att = np.zeros(len(nodes))
        deg = np.zeros(len(nodes), dtype=np.int64)
        for s, a in zip(g.src[m], g.attack_flows[m]):
            att[pos[s]] += a
            deg[pos[s]] += 1
        out.append(Cluster(c, nodes, g.src[m], g.dst[m], p, att, deg))
    return out


def pick_seed(cl: Cluster, strategy: str, rng: np.random.Generator) -> int | None:
    """Global id of the seed node (ties -> lowest global id; nodes are sorted by global id)."""
    if len(cl.nodes) == 0:
        return None
    if strategy == "attack_flow" and cl.attack_out.max() <= 0:
        strategy = "out_degree"
    if strategy == "attack_flow":
        return int(cl.nodes[np.argmax(cl.attack_out)])   # argmax -> first max -> lowest id
    if strategy == "out_degree":
        return int(cl.nodes[np.argmax(cl.out_deg)])
    if strategy == "random":
        cand = cl.nodes[cl.out_deg > 0]
        return int(rng.choice(cand)) if len(cand) else None
    raise ValueError(strategy)


def simulate_cluster(cl: Cluster, n_total: int, seed_node: int | None, gamma: float, steps: int,
                     rng: np.random.Generator):
    """-> states (steps+1, |cluster|) int8, infection events [(t, src, dst)], recovery events [(t, node)]."""
    pos = -np.ones(n_total, dtype=np.int64)
    pos[cl.nodes] = np.arange(len(cl.nodes))
    ls, ld = pos[cl.src], pos[cl.dst]
    st = np.zeros(len(cl.nodes), dtype=np.int8)
    if seed_node is not None:
        st[pos[seed_node]] = I
    hist = np.zeros((steps + 1, len(cl.nodes)), dtype=np.int8)
    hist[0] = st
    infections, recoveries = [], []
    for t in range(1, steps + 1):
        cur = st.copy()                                         # start-of-step states
        att = np.flatnonzero((cur[ls] == I) & (cur[ld] == S))
        hit = att[rng.random(len(att)) < cl.p[att]]
        new_inf = {}
        if len(hit):
            for tgt in np.unique(ld[hit]):
                srcs = hit[ld[hit] == tgt]
                e = srcs[rng.integers(len(srcs))] if len(srcs) > 1 else srcs[0]
                new_inf[tgt] = e
        rec = np.flatnonzero((cur == I) & (rng.random(len(cur)) < gamma))
        for tgt, e in new_inf.items():                         # simultaneous update
            st[tgt] = I
            infections.append((t, int(cl.src[e]), int(cl.dst[e])))
        for v in rec:
            st[v] = R
            recoveries.append((t, int(cl.nodes[v])))
        hist[t] = st
    return hist, infections, recoveries


def run_local_sir(g: HostGraph, P: Partition, cfg: dict, verbose: bool = True) -> dict:
    """All strategies x episodes x clusters. Returns states (n_strat, n_ep, steps+1, N) + event tables."""
    sc = cfg["sir"]
    beta, gamma, steps, n_ep = float(sc["beta"]), float(sc["gamma"]), int(sc["steps"]), int(sc["episodes"])
    strategies = list(sc["strategies"])
    clusters = build_clusters(g, P, beta)
    states = np.zeros((len(strategies), n_ep, steps + 1, g.n), dtype=np.int8)
    seeds = np.full((len(strategies), n_ep, P.k), -1, dtype=np.int64)
    inf_rows, rec_rows = [], []
    base = int(cfg["seed"])
    for si, strat in enumerate(strategies):
        for ep in range(n_ep):
            for cl in clusters:
                # documented, reproducible generator per (strategy, episode, cluster)
                rng = np.random.default_rng([base, si, ep, cl.cid])
                s = pick_seed(cl, strat, rng)
                seeds[si, ep, cl.cid] = -1 if s is None else s
                hist, inf, rec = simulate_cluster(cl, g.n, s, gamma, steps, rng)
                states[si, ep][:, cl.nodes] = hist
                inf_rows += [(strat, ep, cl.cid, t, u, v) for t, u, v in inf]
                rec_rows += [(strat, ep, cl.cid, t, v) for t, v in rec]
        if verbose:
            ever = (states[si] == I).any(1).mean()
            print(f"[local-sir] {strat:11s}: {n_ep} episodes x {P.k} clusters, mean ever-infected frac {ever:.3f}")
    infections = pd.DataFrame(inf_rows, columns=["strategy", "episode", "cluster", "t", "src", "dst"])
    recoveries = pd.DataFrame(rec_rows, columns=["strategy", "episode", "cluster", "t", "node"])
    verify_logs(states, strategies, infections, recoveries)
    return {"states": states, "seeds": seeds, "strategies": strategies, "infections": infections,
            "recoveries": recoveries, "clusters": clusters}


def verify_logs(states, strategies, infections, recoveries) -> None:
    """Sec 3.4.3: infection/recovery logs must agree with the state-change logs."""
    for si, strat in enumerate(strategies):
        x = states[si]
        s2i = int(((x[:, :-1] == S) & (x[:, 1:] == I)).sum())
        i2r = int(((x[:, :-1] == I) & (x[:, 1:] == R)).sum())
        assert s2i == int((infections.strategy == strat).sum()), "infection log mismatch"
        assert i2r == int((recoveries.strategy == strat).sum()), "recovery log mismatch"
        assert not ((x[:, :-1] == R) & (x[:, 1:] != R)).any(), "recovered node left R"


def node_state_log(states, strategies, P: Partition, boundary_nodes: np.ndarray) -> pd.DataFrame:
    """Long table (Sec 3.4.3): simulation id, time step, cluster, global id, local id, state, boundary flag."""
    n_s, n_ep, T1, N = states.shape
    local_id = np.zeros(N, dtype=np.int64)
    for c in range(P.k):
        nodes = np.flatnonzero(P.part == c)
        local_id[nodes] = np.arange(len(nodes))
    idx = np.indices((n_s, n_ep, T1, N)).reshape(4, -1)
    return pd.DataFrame({
        "simulation": [f"{strategies[s]}-{e}" for s, e in zip(idx[0], idx[1])],
        "t": idx[2].astype(np.int16), "cluster": P.part[idx[3]].astype(np.int16), "global_id": idx[3],
        "local_id": local_id[idx[3]], "state": np.array(["S", "I", "R"])[states.reshape(-1)],
        "boundary": boundary_nodes[idx[3]]})


def exposure_analysis(states, strategies, g: HostGraph, P: Partition) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sec 3.4.3 / cross-cluster exposure: a boundary edge whose source is I and destination is S at the
    same time step of the same simulation situation is an inter-cluster exposure possibility."""
    b = np.flatnonzero(P.part[g.src] != P.part[g.dst])
    u, v = g.src[b], g.dst[b]
    rows, per_t = [], []
    for si, strat in enumerate(strategies):
        x = states[si]                                   # (episodes, T+1, N)
        exp_ = (x[:, :, u] == I) & (x[:, :, v] == S)     # (episodes, T+1, |B|)
        for j, e in enumerate(b):
            rows.append({"strategy": strat, "eid": int(e), "src": int(u[j]), "dst": int(v[j]),
                         "p_src": int(P.part[u[j]]), "p_dst": int(P.part[v[j]]), "flows": float(g.flows[e]),
                         "exposed_steps": int(exp_[:, :, j].sum()),
                         "episodes_with_exposure": int(exp_[:, :, j].any(1).sum())})
        per_t += [{"strategy": strat, "t": t, "mean_exposed_edges": float(exp_[:, t].sum(1).mean())}
                  for t in range(x.shape[1])]
    return pd.DataFrame(rows), pd.DataFrame(per_t)
