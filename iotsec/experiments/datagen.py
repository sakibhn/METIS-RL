# PARKED - not part of the thesis draft (Ch. 3-4). Kept for later decisions; NOT used by METIS-RL.ipynb or
# iotsec/experiments/thesis_pipeline.py. See docs/SCOPE.md.
"""Simulated episodes for training Tier 1 and the boundary risk MLP.

Per step t of each episode we store what a gateway can observe at t (static + Tier-0 features), the hidden
state s_t (label), boundary-edge traffic e_uv,t, and which edges transmitted between t and t+1.
Half of the episodes apply random responses so detectors also see restricted / isolated behaviour.
Split 60/20/20 by episode in generation order (all steps of an episode stay in one split).
"""
from __future__ import annotations

import numpy as np

from ..env.simulator import D_ISOLATE, D_RATE, E_BLOCK, NetworkSim


def split_by_episode(n_episodes: int, T: int) -> np.ndarray:
    ep_split = np.zeros(n_episodes, np.int64)
    ep_split[int(0.6 * n_episodes):] = 1
    ep_split[int(0.8 * n_episodes):] = 2
    return np.repeat(ep_split, T)


def generate(sim: NetworkSim, n_episodes: int, seed: int, random_response_frac: float = 0.5,
             verbose: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    g, T = sim.g, sim.T
    static = g.static_features()
    N, B = g.n, len(sim.boundary)
    budget_bytes = n_episodes * T * N * (static.shape[1] + 13) * 4
    if budget_bytes > 2e9:
        n_episodes = max(10, int(n_episodes * 2e9 / budget_bytes))
        print(f"[datagen] capping to {n_episodes} episodes to stay under ~2 GB")
    S = n_episodes * T
    X = np.zeros((S, N, static.shape[1] + 13), np.float32)
    Y = np.zeros((S, N), np.int8)
    EF = np.zeros((S, B, 8), np.float32)
    PREV = np.zeros((S, N), np.int8)
    INF = []
    k = 0
    for ep in range(n_episodes):
        sim.reset(rng)
        randomise = rng.random() < random_response_frac
        for t in range(T):
            X[k] = np.hstack([static, sim.tier0.features()])
            Y[k] = sim.state == 1
            PREV[k] = sim.state
            EF[k] = sim.tier0.edge_feat[sim.boundary]
            if randomise:
                sim.dev_resp[:] = 0
                sim.edge_resp[:] = 0
                sim.dev_resp[rng.random(N) < 0.03] = rng.choice([1, D_RATE, D_ISOLATE])
                sim.edge_resp[sim.boundary[rng.random(B) < 0.05]] = E_BLOCK
            ev = sim.step(rng)
            INF.append(ev["inf_eid"])
            k += 1
        if verbose and (ep % 20 == 0 or ep == n_episodes - 1):
            print(f"\r[datagen] episode {ep + 1}/{n_episodes}  infected frac {sim.ever_infected.mean():.2f}", end="")
    if verbose:
        print()
    return {"X": X[:k], "Y": Y[:k], "EF": EF[:k], "PREV": PREV[:k], "INF": INF,
            "split": split_by_episode(n_episodes, T)[:k], "T": T, "n_episodes": n_episodes}
