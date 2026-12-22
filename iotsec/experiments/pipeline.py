# PARKED - not part of the thesis draft (Ch. 3-4). Kept for later decisions; NOT used by METIS-RL.ipynb or
# iotsec/experiments/thesis_pipeline.py. See docs/SCOPE.md.
"""Staged, cached pipeline. Each stage writes to work_dir and is skipped if its output exists
(pass force={"stage", ...} to recompute). Used identically by METIS-RL.ipynb and scripts/run.py.

stages: ingest, graph, partition, tier2, datagen, tier1, boundary, calibrate, profile, baselines, ddqn, report
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from ..config import load_json, save_json, snapshot_config, work_path
from ..data.ingest import ingest
from ..graph.build import build_graph, graph_stats
from ..graph.partition import Partition, k_sweep, partition_graph

STAGES = ["ingest", "graph", "partition", "tier2", "datagen", "tier1", "boundary", "calibrate", "profile",
          "baselines", "ddqn", "report"]


class Pipeline:
    def __init__(self, cfg: dict, force: set | None = None, verbose: bool = True):
        self.cfg, self.force, self.verbose = cfg, set(force or []), verbose
        self.a = {}  # artifacts in memory
        snapshot_config(cfg)

    def p(self, *parts):
        return work_path(self.cfg, *parts)

    def _need(self, stage, path) -> bool:
        return stage in self.force or not path.exists()

    def log(self, *a):
        if self.verbose:
            print(*a)

    # ------------------------------------------------------------------ stages
    def ingest(self):
        self.a["data"] = ingest(self.cfg, force="ingest" in self.force, verbose=self.verbose)
        return self.a["data"]["summary"]

    def graph(self):
        if "data" not in self.a:
            self.ingest()
        g = build_graph(self.cfg, self.a["data"]["edges"], force="graph" in self.force, verbose=self.verbose)
        self.a["graph"] = g
        out = self.p("graph", "k_sweep.csv")
        if self._need("graph", out):
            from ..graph.build import HostGraph
            real = HostGraph.load(self.p("graph", "real_graph.npz"))
            frames = []
            for name, gg in (("real", real), ("used", g)):
                if name == "used" and g.origin == "dataset":
                    continue
                ks = [k for k in self.cfg["partition"]["k_sweep"] if k < gg.n]
                frames.append(k_sweep(gg, self.cfg, ks).assign(graph=name))
            pd.concat(frames).to_csv(out, index=False)
        self.a["k_sweep"] = pd.read_csv(out)
        return graph_stats(g)

    def partition(self):
        if "graph" not in self.a:
            self.graph()
        f = self.p("partition", "part.npy")
        if self._need("partition", f):
            P = partition_graph(self.a["graph"], self.cfg)
            np.save(f, P.part)
            save_json({"k": P.k, "method": P.method, "backend": P.backend, **P.info}, self.p("partition", "report.json"))
            P.boundary_table(self.a["graph"]).to_csv(self.p("partition", "boundary_edges.csv"), index=False)
        rep = load_json(self.p("partition", "report.json"))
        self.a["P"] = Partition(np.load(f), rep["k"], rep["method"], rep["backend"], rep)
        self.log(f"[partition] {rep['method']}/{rep['backend']} k={rep['k']} sizes={rep['sizes']} "
                 f"boundary_edges={rep['boundary_edges_directed']} cut_flow_share={rep['cut_flow_share']:.4f}")
        return rep

    def _sim(self):
        from ..env.simulator import NetworkSim
        if "P" not in self.a:
            self.partition()
        if "data" not in self.a:
            self.ingest()
        sim = NetworkSim(self.a["graph"], self.a["P"], self.a["data"], self.cfg)
        if "tier2_flags" in self.a:
            sim.emitter.set_tier2(*self.a["tier2_flags"])
        return sim

    def tier2(self):
        import joblib
        f = self.p("models", "tier2_rf.joblib")
        if "data" not in self.a:
            self.ingest()
        if self._need("tier2", f):
            from ..detect.tier2 import train_tier2
            rf, fa, fn, m = train_tier2(self.a["data"]["pool_attack"], self.a["data"]["pool_normal"], self.cfg,
                                        self.cfg["seed"])
            joblib.dump(rf, f)
            np.savez(self.p("models", "tier2_flags.npz"), a=fa, n=fn)
            save_json(m, self.p("models", "tier2_metrics.json"))
        z = np.load(self.p("models", "tier2_flags.npz"))
        self.a["tier2_flags"] = (z["a"], z["n"])
        self.a["rf"] = joblib.load(f)
        m = load_json(self.p("models", "tier2_metrics.json"))
        self.log(f"[tier2] RF out-of-fold macro-F1 {m['oof_macro_f1']:.4f} (attack {m['n_attack']}, normal {m['n_normal']})")
        return m

    def datagen(self):
        f = self.p("datagen", "episodes.npz")
        if "tier2_flags" not in self.a:
            self.tier2()
        if self._need("datagen", f):
            from .datagen import generate
            sim = self._sim()
            self.log(f"[datagen] epidemic: {sim.epi.info()}")
            save_json(sim.epi.info(), self.p("datagen", "epidemic.json"))
            d = generate(sim, int(self.cfg["tier1"]["train_episodes"]), self.cfg["seed"] + 7, verbose=self.verbose)
            lens = np.array([len(x) for x in d["INF"]])
            np.savez_compressed(f, X=d["X"], Y=d["Y"], EF=d["EF"], PREV=d["PREV"], split=d["split"],
                                INF=np.concatenate(d["INF"]) if lens.sum() else np.zeros(0, np.int64), INF_len=lens)
        z = np.load(f)
        inf = np.split(z["INF"], np.cumsum(z["INF_len"])[:-1])
        self.a["dg"] = {"X": z["X"], "Y": z["Y"], "EF": z["EF"], "PREV": z["PREV"], "split": z["split"], "INF": inf}
        y = z["Y"]
        self.log(f"[datagen] samples={len(y)} nodes={y.shape[1]} infected share={y.mean():.4f}")

    def tier1(self):
        from ..detect.tier1_graphsage import GraphSAGE, binary_metrics, train_graphsage
        if "dg" not in self.a:
            self.datagen()
        if "P" not in self.a:
            self.partition()
        g, P = self.a["graph"], self.a["P"]
        intra = P.part[g.src] == P.part[g.dst]
        views = {"local": (g.src[intra], g.dst[intra]), "central": (g.src, g.dst)}
        dg = self.a["dg"]
        for name, (s, d) in views.items():
            f = self.p("models", f"tier1_{name}.pt")
            if self._need("tier1", f):
                self.log(f"[tier1] training {name} view ({len(s)} edges)")
                model, m = train_graphsage(dg["X"], dg["Y"].astype(np.float32), dg["split"], g.n, s, d,
                                           self.cfg, self.cfg["seed"], self.verbose)
                torch.save(model.state_dict(), f)
                te = dg["split"] == 2
                m["tier0_score_only_test"] = binary_metrics(dg["Y"][te].reshape(-1),
                                                            dg["X"][te][:, :, -1].reshape(-1), thr=0.3)
                save_json(m, self.p("models", f"tier1_{name}_metrics.json"))
            model = GraphSAGE(dg["X"].shape[2], int(self.cfg["tier1"]["hidden"]))
            model.load_state_dict(torch.load(f, map_location="cpu"))
            self.a[f"tier1_{name}_model"] = model
            self.a[f"tier1_{name}_edges"] = (s, d)
            m = load_json(self.p("models", f"tier1_{name}_metrics.json"))
            self.log(f"[tier1] {name}: test macro-F1 {m['test']['macro_f1']:.4f} AUC {m['test']['auc']:.4f} "
                     f"| Tier-0 score alone AUC {m['tier0_score_only_test']['auc']:.4f}")

    def tier1_view(self, name="local", quantize=None):
        from ..detect.tier1_graphsage import Tier1
        if f"tier1_{name}_model" not in self.a:
            self.tier1()
        q = self.cfg["tier1"]["quantize_int8"] if quantize is None else quantize
        s, d = self.a[f"tier1_{name}_edges"]
        return Tier1(self.a[f"tier1_{name}_model"], self.a["graph"].n, s, d, quantize=q)

    def boundary(self):
        from ..detect.boundary import RiskMLP, edge_labels, edge_z, structural_features, train_risk_mlp
        f = self.p("models", "risk_mlp.pt")
        t1 = self.tier1_view("local", quantize=False)
        g, P, dg = self.a["graph"], self.a["P"], self.a["dg"]
        beids = np.flatnonzero(P.part[g.src] != P.part[g.dst])
        if self._need("boundary", f):
            q = structural_features(g, P, beids)
            Zs, Ys, Ss = [], [], []
            for k in range(len(dg["X"])):
                b, h = t1.infer(dg["X"][k])
                Zs.append(edge_z(h, b, g.src[beids], g.dst[beids], dg["EF"][k], q))
                Ys.append(edge_labels(dg["PREV"][k], g.src[beids], g.dst[beids], beids, dg["INF"][k]))
                Ss.append(np.full(len(beids), dg["split"][k]))
            Z, Y, S = np.vstack(Zs), np.concatenate(Ys), np.concatenate(Ss)
            self.log(f"[boundary] {len(beids)} boundary edges, {len(Y)} samples, class counts {np.bincount(Y, minlength=3)}")
            model, m = train_risk_mlp(Z, Y, S, self.cfg, self.cfg["seed"], self.verbose)
            torch.save(model.state_dict(), f)
            save_json(m, self.p("models", "risk_mlp_metrics.json"))
        model = RiskMLP(32 + 1 + 32 + 1 + 8 + 4, int(self.cfg["boundary"]["hidden"]))
        model.load_state_dict(torch.load(f, map_location="cpu"))
        self.a["risk"] = model.eval()
        m = load_json(self.p("models", "risk_mlp_metrics.json"))
        self.log(f"[boundary] risk MLP test macro-F1 {m['test']['macro_f1']:.4f} "
                 f"propagation recall {m['test']['propagation_recall']:.4f} "
                 f"exposure recall/precision {m['test'].get('exposure_recall', float('nan')):.3f}/"
                 f"{m['test'].get('exposure_precision', float('nan')):.3f}")
        return m

    def calibrate(self):
        """Thresholds for rule baselines, chosen on TRAIN/VAL data only."""
        from sklearn.metrics import f1_score
        f = self.p("models", "thresholds.json")
        if self._need("calibrate", f):
            if "dg" not in self.a:
                self.datagen()
            dg = self.a["dg"]
            tr = dg["split"] == 0
            s = dg["X"][tr][:, :, -1].reshape(-1)
            y = dg["Y"][tr].reshape(-1)
            sub = np.random.default_rng(0).choice(len(s), min(len(s), 200000), replace=False)
            grid = np.quantile(s[sub], np.linspace(0.5, 0.995, 60))
            f1s = [f1_score(y[sub], s[sub] > t, zero_division=0) for t in grid]
            save_json({"tier0": float(grid[int(np.argmax(f1s))]), "belief": 0.5, "risk": 0.5}, f)
        self.a["thr"] = load_json(f)
        self.log(f"[calibrate] thresholds {self.a['thr']}")
        return self.a["thr"]

    def profile(self):
        from ..profiling.costs import profile_costs
        f = self.p("cost_profile.json")
        if "risk" not in self.a:
            self.boundary()
        if "rf" not in self.a:
            self.tier2()
        if self._need("profile", f):
            profile_costs(self._sim(), self.tier1_view("local", quantize=False), self.a["risk"], self.a["rf"],
                          self.cfg, f, self.verbose)
            torch.set_num_threads(max(1, torch.get_num_threads()))
        self.a["prof"] = load_json(f)
        return self.a["prof"]

    # ------------------------------------------------------------------ env factory
    def make_env(self, budget_frac=None, ignore_budget=False, **kw):
        from ..env.gym_env import ContainmentEnv
        for need, fn in (("prof", self.profile), ("thr", self.calibrate)):
            if need not in self.a:
                fn()
        if "_t1_local" not in self.a:
            self.a["_t1_local"] = self.tier1_view("local")
            self.a["_t1_central"] = self.tier1_view("central")
        return ContainmentEnv(self._sim(), self.a["_t1_local"], self.a["risk"], self.a["prof"], self.cfg,
                              budget_frac=budget_frac, ignore_budget=ignore_budget,
                              tier1_central=self.a["_t1_central"], **kw)

    def baselines(self):
        from ..agents.baselines import REGISTRY
        from .evaluate import evaluate_policies
        f = self.p("results", "baselines.csv")
        if self._need("baselines", f):
            names = [n for n in self.cfg["eval"]["policies"] if n in REGISTRY]
            pols = {n: REGISTRY[n](self.a.get("thr") or self.calibrate()) for n in names}
            t0 = time.time()
            df = evaluate_policies(self.make_env, pols, self.cfg, list(self.cfg["env"]["budget_frac_sweep"]),
                                   verbose=self.verbose)
            df.to_csv(f, index=False)
            self.log(f"[baselines] done in {time.time() - t0:.0f}s")
        self.a["baselines"] = pd.read_csv(f)
        return self.a["baselines"]

    def ddqn(self):
        from ..agents.ddqn import DDQNAgent, train_ddqn
        from .evaluate import evaluate_policies
        f = self.p("models", "ddqn.pt")
        if self._need("ddqn", f):
            t0 = time.time()
            agent, hist = train_ddqn(lambda b: self.make_env(b), self.cfg, self.cfg["seed"], self.verbose)
            agent.save(f)
            pd.DataFrame(hist).to_csv(self.p("results", "ddqn_training.csv"), index=False)
            self.log(f"[ddqn] trained in {time.time() - t0:.0f}s")
        agent = DDQNAgent(self.cfg, self.cfg["seed"])
        agent.load(f)
        self.a["agent"] = agent
        fe = self.p("results", "ddqn_eval.csv")
        if self._need("ddqn", fe):
            df = evaluate_policies(self.make_env, {"ddqn": agent}, self.cfg,
                                   list(self.cfg["env"]["budget_frac_sweep"]), verbose=self.verbose)
            df.to_csv(fe, index=False)
        self.a["ddqn_eval"] = pd.read_csv(fe)
        return self.a["ddqn_eval"]

    def report(self):
        from .report import make_report
        frames = [self.a.get("baselines"), self.a.get("ddqn_eval")]
        df = pd.concat([x for x in frames if x is not None], ignore_index=True)
        return make_report(df, self.cfg, self.p("results"), self.verbose)

    def run(self, stages=None):
        for s in stages or STAGES:
            t0 = time.time()
            getattr(self, s)()
            self.log(f"--- stage {s} done ({time.time() - t0:.1f}s)")
        return self


# ---------------------------------------------------------------------- experiment arms
def arm_overrides(cfg: dict) -> dict[str, dict]:
    """Named sensitivity arms from the config (CLAUDE.md §5, §8, §9, §3 rule 1)."""
    arms = {}
    for m in ("metis", "random", "subnet"):
        arms[f"partition_{m}"] = {"partition.method": m}
    for t in cfg["epidemic"]["t_mult_sweep"]:
        for gm in cfg["epidemic"]["gamma_sweep"]:
            arms[f"epi_T{t}_g{gm}"] = {"epidemic.t_mult": t, "epidemic.gamma": gm}
    arms["cluster_isolated"] = {"epidemic.mode": "cluster_isolated"}
    arms["SIS"] = {"epidemic.model": "SIS"}
    for c in cfg["env"]["collateral_sweep"]:
        arms[f"collateral_{c}"] = {"env.reward.collateral": c}
    return arms


def run_arm(cfg: dict, name: str, overrides: dict, stages=None, verbose=True) -> Pipeline:
    """Same pipeline in its own work_dir (<work_dir>_arms/<name>), sharing the ingest cache."""
    import copy

    from ..config import set_dotted
    c = copy.deepcopy(cfg)
    if not c["paths"].get("ingest_dir"):
        c["paths"]["ingest_dir"] = str(work_path(cfg, "ingest"))
    c["paths"]["work_dir"] = str(work_path(cfg, mkdir=False)) + f"_arms/{name}"
    for k, v in overrides.items():
        set_dotted(c, k, v)
    return Pipeline(c, verbose=verbose).run(stages)
