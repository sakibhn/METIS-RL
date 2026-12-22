# PARKED - not part of the thesis draft (Ch. 3-4). Kept for later decisions; NOT used by METIS-RL.ipynb or
# iotsec/experiments/thesis_pipeline.py. See docs/SCOPE.md.
"""Measure per-stage CPU cost (validity rule 5) and write cost_profile.json.

Run it ON the target (Raspberry Pi) or inside `docker run --cpus=1 --memory=2g`; the file records the
platform it was measured on. The env loads costs from this file — no hardcoded constants.
Stages: Tier 0 (feature extraction + anomaly score, per device), Tier 1 GraphSAGE per partition
(fp32 and int8; fitted as a + b*n_nodes + c*n_edges), Tier 2 RF per device-window, boundary risk MLP +
message serialisation per edge, response rule update, plus peak RSS.
"""
from __future__ import annotations

import os
import platform
import time

import numpy as np
import torch

from ..config import save_json


def _time_ms(fn, repeats: int) -> float:
    fn()  # warm
    ts = []
    for _ in range(repeats):
        t0 = time.process_time_ns()
        fn()
        ts.append((time.process_time_ns() - t0) / 1e6)
    return float(np.median(ts))


def _wall_ms(fn, repeats: int) -> float:
    fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        fn()
        ts.append((time.perf_counter_ns() - t0) / 1e6)
    return float(np.median(ts))


def profile_costs(sim, tier1_local, risk_mlp, rf, cfg: dict, out_path, verbose: bool = True) -> dict:
    import psutil
    threads = int(cfg["profiling"]["threads"])
    torch.set_num_threads(threads)
    reps = int(cfg["profiling"]["repeats"])
    rng = np.random.default_rng(0)
    g, P = sim.g, sim.P
    sim.reset(rng, "random")
    fl = sim.flows

    # Tier 0: observe() over all devices for one window; per-device cost = total / N
    t0_total = _wall_ms(lambda: sim.tier0.observe(fl, warmup=False), reps)
    # Tier 1 per partition, fp32 and int8
    x = np.hstack([g.static_features(), sim.tier0.features()])
    q = tier1_local.__class__(tier1_local.model, tier1_local.n, tier1_local.src_np, tier1_local.dst_np,
                              quantize=True)
    # (a) the real partitions; (b) contiguous BFS subgraphs over a range of sizes so a + b*n + c*e is
    # identifiable even when METIS makes all partitions the same size.
    sets = [np.flatnonzero(P.part == p) for p in range(P.k)]
    adj = [[] for _ in range(g.n)]
    for s_, d_ in zip(g.src, g.dst):
        adj[s_].append(d_)
        adj[d_].append(s_)
    for size in np.unique(np.geomspace(8, g.n, 8).astype(int)):
        seen, frontier = {0}, [0]
        while frontier and len(seen) < size:
            nxt = []
            for a in frontier:
                for b in adj[a]:
                    if b not in seen and len(seen) < size:
                        seen.add(b)
                        nxt.append(b)
            frontier = nxt
        sets.append(np.array(sorted(seen)))
    rows, rows_q = [], []
    for nodes in sets:
        xs = x[nodes]
        sub, subq = tier1_local.subgraph(nodes), q.subgraph(nodes)
        rows.append((len(nodes), len(sub.src_np), _wall_ms(lambda: sub.infer(xs), reps)))
        rows_q.append((len(nodes), len(subq.src_np), _wall_ms(lambda: subq.infer(xs), reps)))

    def fit(rs):
        from scipy.optimize import nnls
        A = np.array([[1, r[0], r[1]] for r in rs], float)
        y = np.array([r[2] for r in rs])
        coef, _ = nnls(A, y)
        return [float(c) for c in coef]
    rows_part, rows_part_q = rows[:P.k], rows_q[:P.k]

    # Tier 2: RF over one device-window of flows (mean window size of an infected device)
    win = max(int(round(sim.emitter.rate.mean() * cfg["emission"]["attack_rate_mult"])), 1)
    Xw = sim.emitter.A[rng.integers(0, len(sim.emitter.A), win)]
    t2 = _wall_ms(lambda: rf.predict(Xw), max(10, reps // 5))
    # boundary: risk MLP on one z + serialise/deserialise a 132-byte message
    z = np.zeros((1, risk_mlp.x_mean.shape[0]), np.float32)
    msg = np.zeros(33, np.float32)
    bnd = _wall_ms(lambda: (risk_mlp.proba(z), np.frombuffer(msg.tobytes(), np.float32)), reps)
    rule = _wall_ms(lambda: sim.multipliers(), reps) / max(g.n, 1)

    prof = {
        "platform": {"machine": platform.machine(), "processor": platform.processor(),
                     "system": platform.system(), "python": platform.python_version(),
                     "torch": torch.__version__, "torch_threads": threads, "cpu_count": os.cpu_count(),
                     "container_note": os.environ.get("IOTSEC_PROFILE_NOTE", "not in a capped container")},
        "tier0_per_device_ms": t0_total / g.n,
        "tier1_fp32_coef_ms": fit(rows), "tier1_int8_coef_ms": fit(rows_q),
        "tier1_partition_samples": [{"n": r[0], "e": r[1], "fp32_ms": r[2], "int8_ms": rq[2]}
                                    for r, rq in zip(rows_part, rows_part_q)],
        "tier1_size_sweep": [{"n": r[0], "e": r[1], "fp32_ms": r[2], "int8_ms": rq[2]}
                             for r, rq in zip(rows[P.k:], rows_q[P.k:])],
        "tier2_per_device_ms": t2, "tier2_window_flows": win,
        "boundary_per_edge_ms": bnd, "boundary_bytes_per_message": int(cfg["boundary"]["bytes_per_message"]),
        "response_rule_ms": rule,
        "peak_rss_mb": psutil.Process().memory_info().rss / 2**20,
        "use_int8": bool(cfg["tier1"]["quantize_int8"]),
    }
    save_json(prof, out_path)
    if verbose:
        print(f"[profile] tier0/device {prof['tier0_per_device_ms']*1e3:.1f} µs | tier1 int8 "
              f"{prof['tier1_int8_coef_ms']} | tier2/device {t2:.2f} ms | boundary/edge {bnd:.3f} ms")
    return prof


def tier1_cost(prof: dict, n_nodes: int, n_edges: int) -> float:
    a, b, c = prof["tier1_int8_coef_ms" if prof.get("use_int8", True) else "tier1_fp32_coef_ms"]
    return a + b * n_nodes + c * n_edges
