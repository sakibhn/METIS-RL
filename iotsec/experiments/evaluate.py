# PARKED - not part of the thesis draft (Ch. 3-4). Kept for later decisions; NOT used by METIS-RL.ipynb or
# iotsec/experiments/thesis_pipeline.py. See docs/SCOPE.md.
"""Run policies on the env and collect per-episode raw metrics."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..agents.baselines import UPPER_BOUNDS

METRICS = ["cross_infections", "infections", "partitions_reached", "time_to_first_cross", "final_infected_frac",
           "time_to_contain", "benign_restricted_pct", "bytes_per_step", "optional_cost_ms_per_step", "raw_return"]


def run_episodes(env, policy, seeds: list[int], episodes_per_seed: int, seed_strategy: str | None = None,
                 tag: dict | None = None) -> list[dict]:
    rows = []
    for s in seeds:
        for e in range(episodes_per_seed):
            ep_seed = 1_000_003 * (s + 1) + e          # identical worlds across policies (common random numbers)
            opts = {"seed_strategy": seed_strategy} if seed_strategy else None
            obs, info = env.reset(seed=ep_seed, options=opts)
            policy.reset(env)
            done, lat = False, []
            while not done:
                t0 = time.perf_counter()
                action = policy.act(env, obs, info)
                lat.append((time.perf_counter() - t0) * 1e3)
                obs, _, done, _, info = env.step(action)
            m = info["episode"]
            m.pop("action_counts", None)
            rows.append({"policy": policy.name, "seed": s, "episode": e, "budget_frac": env.budget_frac,
                         "ignore_budget": env.ignore_budget, "decision_ms": float(np.mean(lat)),
                         **(tag or {}), **m})
    return rows


def evaluate_policies(make_env, policies: dict, cfg: dict, budget_fracs: list[float], seed_strategy=None,
                      verbose=True) -> pd.DataFrame:
    ec = cfg["eval"]
    seeds = list(range(int(ec["n_seeds"])))
    rows = []
    for name, pol in policies.items():
        fracs = [budget_fracs[-1]] if name in UPPER_BOUNDS or name in ("no_response", "block_all_boundary",
                                                                        "darktrace_rule") else budget_fracs
        for f in fracs:
            env = make_env(f, ignore_budget=name in UPPER_BOUNDS)
            t0 = time.time()
            r = run_episodes(env, pol, seeds, int(ec["episodes_per_seed"]), seed_strategy)
            rows += r
            if verbose:
                d = pd.DataFrame(r)
                print(f"  [eval] {name:20s} B={f:<5} cross {d.cross_infections.mean():6.2f} "
                      f"inf {d.infections.mean():6.1f} benign% {d.benign_restricted_pct.mean():6.2f} "
                      f"({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)
    # budget-independent policies apply to every budget level on the curve
    flat = df[df.policy.isin(list(UPPER_BOUNDS) + ["no_response", "block_all_boundary", "darktrace_rule"])]
    extra = [flat.assign(budget_frac=f) for f in budget_fracs[:-1]]
    return pd.concat([df] + extra, ignore_index=True)
