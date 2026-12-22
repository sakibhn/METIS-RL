# PARKED - not part of the thesis draft (Ch. 3-4). Kept for later decisions; NOT used by METIS-RL.ipynb or
# iotsec/experiments/thesis_pipeline.py. See docs/SCOPE.md.
"""Validity-rule tests on a small synthetic network (no dataset needed).
Run: python -m pytest tests -q     (or: python tests/test_core.py)"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from iotsec.config import load_config  # noqa: E402
from iotsec.data.ingest import Reservoir  # noqa: E402
from iotsec.data.schema import FLOW_FEATS, parse_ports  # noqa: E402
from iotsec.graph.build import EDGE_HIST_COLS, from_edge_table, overlay_graph  # noqa: E402
from iotsec.graph.partition import partition_graph  # noqa: E402


def _cfg():
    return load_config(None, ["paths.work_dir=runs/_test", "graph.overlay.n=120", "partition.k=4",
                              "partition.backend=fallback", "epidemic.t_mult=4.0"])


def _world(cfg):
    rng = np.random.default_rng(0)
    real = pd.DataFrame({"src": [f"h{i}" for i in range(20)], "dst": [f"h{(i * 7 + 3) % 20}" for i in range(20)],
                         "flows": rng.integers(1, 1000, 20), "pkts": 10, "bytes": 1000, "attack_flows": [5] + [0] * 19,
                         "t_first": 0.0, "t_last": 1.0})
    for c in EDGE_HIST_COLS:
        real[c] = 1
    g = overlay_graph(from_edge_table(real[real.src != real.dst]), cfg, rng)
    P = partition_graph(g, cfg)

    def pool(n, attack):
        d = pd.DataFrame({c: rng.random(n) * (10 if attack else 1) for c in FLOW_FEATS})
        d["proto_code"] = rng.integers(0, 4, n)
        d["dport"] = rng.choice([23, 80] if attack else [53, 443], n)
        return d
    pools = {"pool_attack": pool(500, True), "pool_normal": pool(500, False)}
    return g, P, pools


def test_parse_ports():
    s = pd.Series(["80", "0x0303", "-1", None, "abc", 443])
    assert parse_ports(s).tolist() == [80, 771, -1, -1, -1, 443]


def test_reservoir_size_and_uniformity():
    r = Reservoir(100, np.random.default_rng(0))
    for i in range(20):
        r.add(pd.DataFrame({"x": np.arange(i * 1000, (i + 1) * 1000)}))
    x = r.result()["x"].to_numpy()
    assert len(x) == 100 and 6000 < x.mean() < 14000


def test_partition_covers_all_nodes():
    cfg = _cfg()
    g, P, _ = _world(cfg)
    assert len(P.part) == g.n and P.k == 4 and set(np.unique(P.part)) == set(range(4))
    assert P.info["boundary_edges_directed"] > 0


def test_global_sir_crosses_cut_edges_and_actions_matter():
    from iotsec.env.simulator import NetworkSim
    cfg = _cfg()
    g, P, pools = _world(cfg)
    sim = NetworkSim(g, P, pools, cfg)
    rng = np.random.default_rng(1)
    crossed = 0
    for _ in range(30):
        sim.reset(rng, "out_degree")
        while not sim.done:
            ev = sim.step(rng)
            crossed += int(ev["inf_cross"].sum())
            # every recorded infection source was infected at the start of the step
            assert np.all(ev["prev_state"][ev["inf_src"]] == 1)
            assert np.all(ev["prev_state"][ev["inf_dst"]] == 0)
    assert crossed > 0, "global epidemic must be able to cross partitions (validity rule 1)"
    # blocking every edge stops all transmission (validity rule 3: actions change the epidemic)
    sim.reset(rng, "out_degree")
    sim.edge_resp[:] = 2
    while not sim.done:
        assert len(sim.step(rng)["inf_dst"]) == 0


def test_gnn_input_has_no_state():
    from iotsec.env.simulator import NetworkSim
    from iotsec.experiments.datagen import generate
    cfg = _cfg()
    g, P, pools = _world(cfg)
    d = generate(NetworkSim(g, P, pools, cfg), 3, 0, verbose=False)
    assert d["X"].shape[2] == 9 + 13           # static + Tier-0 only (validity rule 2)


def test_budget_never_exceeded():
    from iotsec.detect.tier1_graphsage import GraphSAGE, Tier1
    from iotsec.env.gym_env import ContainmentEnv
    from iotsec.env.simulator import NetworkSim
    cfg = _cfg()
    g, P, pools = _world(cfg)
    prof = {"tier0_per_device_ms": 0.002, "tier1_int8_coef_ms": [0.3, 0.01, 0.0], "tier2_per_device_ms": 5.0,
            "boundary_per_edge_ms": 0.05, "response_rule_ms": 0.001, "use_int8": True}
    intra = P.part[g.src] == P.part[g.dst]
    t1 = Tier1(GraphSAGE(22), g.n, g.src[intra], g.dst[intra])
    for mode, val in (("frac", 0.02), ("ms", 3.0)):
        cfg["env"]["budget_mode"] = mode
        env = ContainmentEnv(NetworkSim(g, P, pools, cfg), t1, None, prof, cfg, budget_frac=val, tier1_central=t1)
        rng = np.random.default_rng(0)
        obs, info = env.reset(seed=0)
        done = False
        while not done:
            act = rng.integers(0, 6, env.n_items)
            obs, r, done, _, info = env.step({"act": act, "prio": rng.random(env.n_items)})
            spent = np.bincount(env.gateway, weights=info["cost"], minlength=env.K)
            assert np.all(spent <= env.budget_opt + 1e-9), "budget exceeded (validity rule 4)"
            assert np.isfinite(obs).all()
        assert "episode" in info


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
