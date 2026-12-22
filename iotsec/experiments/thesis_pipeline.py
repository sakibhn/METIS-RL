"""Thesis pipeline — Chapter 3-4 only. Each stage is cached in work_dir; force={"stage"} recomputes.

stages: ingest (4.1) -> graph (3.2) -> partition (3.3, 3.3.2) -> local_sir (3.4) -> exposure (3.4.3)
        -> graphsage (3.5, 4.1.1-4.1.3) -> embeddings (4.1.4) -> classifier (4.1.5-4.1.6)
Not implemented because the draft does not specify them yet: cross-edge traffic classification
(Sec 4.2 is a stub: normal / suspicious / botnet propagation) and the global model / joint decision of
Fig. 3.1.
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

STAGES = ["ingest", "graph", "partition", "local_sir", "exposure", "graphsage", "embeddings", "classifier"]


class ThesisPipeline:
    def __init__(self, cfg: dict, force: set | None = None, verbose: bool = True):
        self.cfg, self.force, self.verbose = cfg, set(force or []), verbose
        self.a = {}
        snapshot_config(cfg)

    def p(self, *parts):
        return work_path(self.cfg, *parts)

    def need(self, stage, path):
        return stage in self.force or not path.exists()

    def log(self, *x):
        if self.verbose:
            print(*x)

    def _req(self, key, stage):
        if key not in self.a:
            getattr(self, stage)()

    # -------------------------------------------------------------- Sec 4.1 / 3.2
    def ingest(self):
        self.a["data"] = ingest(self.cfg, force="ingest" in self.force, verbose=self.verbose)
        return self.a["data"]["summary"]

    def graph(self):
        self._req("data", "ingest")
        g = build_graph(self.cfg, self.a["data"]["edges"], force="graph" in self.force, verbose=self.verbose)
        self.a["graph"] = g
        f = self.p("graph", "k_sweep.csv")
        if self.need("graph", f):
            k_sweep(g, self.cfg, [k for k in self.cfg["partition"]["k_sweep"] if k < g.n]).to_csv(f, index=False)
        self.a["k_sweep"] = pd.read_csv(f)
        return graph_stats(g)

    # -------------------------------------------------------------- Sec 3.3, 3.3.2
    def partition(self):
        self._req("graph", "graph")
        f = self.p("partition", "part.npy")
        g = self.a["graph"]
        if self.need("partition", f):
            P = partition_graph(g, self.cfg)
            np.save(f, P.part)
            save_json({"k": P.k, "method": P.method, "backend": P.backend, **P.info}, self.p("partition", "report.json"))
            P.boundary_table(g).to_csv(self.p("partition", "boundary_edges.csv"), index=False)
        rep = load_json(self.p("partition", "report.json"))
        self.a["P"] = Partition(np.load(f), rep["k"], rep["method"], rep["backend"], rep)
        self.log(f"[partition] {rep['method']}/{rep['backend']} k={rep['k']} sizes={rep['sizes']} "
                 f"weighted_cut={rep['weighted_cut']} boundary_edges={rep['boundary_edges_directed']}")
        return rep

    # -------------------------------------------------------------- Sec 3.4
    def local_sir(self):
        from ..epidemic.local_sir import node_state_log, run_local_sir
        self._req("P", "partition")
        g, P = self.a["graph"], self.a["P"]
        f = self.p("sir", "states.npz")
        if self.need("local_sir", f):
            r = run_local_sir(g, P, self.cfg, self.verbose)
            np.savez_compressed(f, states=r["states"], seeds=r["seeds"], strategies=np.array(r["strategies"]))
            r["infections"].to_csv(self.p("sir", "infection_log.csv"), index=False)
            r["recoveries"].to_csv(self.p("sir", "recovery_log.csv"), index=False)
            if self.cfg["sir"].get("write_node_log", True):
                bnodes = np.zeros(g.n, bool)
                b = P.part[g.src] != P.part[g.dst]
                bnodes[g.src[b]] = True
                bnodes[g.dst[b]] = True
                node_state_log(r["states"], r["strategies"], P, bnodes).to_parquet(
                    self.p("sir", "node_state_log.parquet"), index=False)
        z = np.load(f)
        self.a["states"], self.a["strategies"] = z["states"], [str(s) for s in z["strategies"]]
        st = self.a["states"]
        for si, s in enumerate(self.a["strategies"]):
            self.log(f"[local-sir] {s:11s}: share of node-steps infected {np.mean(st[si] == 1):.4f}, "
                     f"ever-infected frac {np.mean((st[si] == 1).any(1)):.3f}")

    def exposure(self):
        from ..epidemic.local_sir import exposure_analysis
        self._req("states", "local_sir")
        f = self.p("sir", "boundary_exposure.csv")
        if self.need("exposure", f):
            per_edge, per_t = exposure_analysis(self.a["states"], self.a["strategies"], self.a["graph"], self.a["P"])
            per_edge.to_csv(f, index=False)
            per_t.to_csv(self.p("sir", "boundary_exposure_by_t.csv"), index=False)
        self.a["exposure"] = pd.read_csv(f)
        s = self.a["exposure"].groupby("strategy")[["exposed_steps", "episodes_with_exposure"]].sum()
        self.log(f"[exposure] boundary edges with I->S exposure (summed over episodes/steps):\n{s}")
        return self.a["exposure"]

    # -------------------------------------------------------------- Sec 3.5, 4.1.1-4.1.4
    def _batcher(self, si):
        from ..detect.graphsage_thesis import SnapshotBatcher, intra_cluster_features
        g, P = self.a["graph"], self.a["P"]
        static = intra_cluster_features(g, P)
        return SnapshotBatcher(g, P, static, self.a["states"][si], int(self.cfg["graphsage"]["graphs_per_batch"]))

    def graphsage(self):
        from ..detect.graphsage_thesis import LocalGraphSAGE, split_episodes, train_local_graphsage
        self._req("states", "local_sir")
        n_ep = self.a["states"].shape[1]
        self.a["split"] = split_episodes(n_ep, int(self.cfg["seed"]))
        np.save(self.p("models", "episode_split.npy"), self.a["split"])
        rows = []
        for si, strat in enumerate(self.a["strategies"]):
            f = self.p("models", f"graphsage_{strat}.pt")
            if self.need("graphsage", f):
                self.log(f"[graphsage] seed strategy = {strat}")
                t0 = time.time()
                model, m = train_local_graphsage(self._batcher(si), self.a["split"], self.cfg,
                                                 int(self.cfg["seed"]), self.verbose)
                m["train_seconds"] = time.time() - t0
                torch.save(model.state_dict(), f)
                save_json(m, self.p("models", f"graphsage_{strat}_metrics.json"))
            m = load_json(self.p("models", f"graphsage_{strat}_metrics.json"))
            model = LocalGraphSAGE(12, int(self.cfg["graphsage"]["hidden"]))
            model.load_state_dict(torch.load(f, map_location="cpu"))
            self.a[f"sage_{strat}"] = model
            rows += [{"strategy": strat, "model": "GraphSAGE", **m["test"]},
                     {"strategy": strat, "model": "persistence", **m["test_persistence"]}]
        self.a["graphsage_table"] = pd.DataFrame(rows)
        self.a["graphsage_table"].to_csv(self.p("results", "graphsage_test.csv"), index=False)
        return self.a["graphsage_table"]

    def embeddings(self):
        from ..detect.graphsage_thesis import compute_embeddings
        if "split" not in self.a:
            self.graphsage()
        for si, strat in enumerate(self.a["strategies"]):
            f = self.p("embeddings", f"emb_{strat}.npy")
            if self.need("embeddings", f):
                np.save(f, compute_embeddings(self.a[f"sage_{strat}"], self._batcher(si)))
            self.a[f"emb_{strat}"] = np.load(f, mmap_mode="r")
            self.log(f"[embeddings] {strat}: {self.a[f'emb_{strat}'].shape} (episode, t, node, 32)")

    # -------------------------------------------------------------- Sec 4.1.5-4.1.6
    def classifier(self):
        from ..agents.bandit import (flatten, per_cluster_report, predict_bandit, train_bandit,
                                     train_supervised)
        if "emb_" + self.a.get("strategies", ["?"])[0] not in self.a:
            self.embeddings()
        f = self.p("results", "classifier_per_cluster.csv")
        if self.need("classifier", f):
            split, part, seed = self.a["split"], self.a["P"].part, int(self.cfg["seed"])
            frames, hist = [], []
            for si, strat in enumerate(self.a["strategies"]):
                emb, st = np.asarray(self.a[f"emb_{strat}"]), self.a["states"][si]
                Xtr, ytr, _, _ = flatten(emb, st, part, np.flatnonzero(split == 0))
                Xva, yva, _, _ = flatten(emb, st, part, np.flatnonzero(split == 1))
                Xte, yte, ste, cte = flatten(emb, st, part, np.flatnonzero(split == 2))
                self.log(f"[classifier] {strat}: train {len(ytr)} (bot share {ytr.mean():.4f}), test {len(yte)}")
                q, h = train_bandit(Xtr, ytr, Xva, yva, self.cfg, seed, self.verbose)
                torch.save(q.state_dict(), self.p("models", f"bandit_{strat}.pt"))
                hist += [{"strategy": strat, **x} for x in h]
                sup = train_supervised(Xtr, ytr, seed)
                for name, pred in (("bandit (DQN-like, gamma=0)", predict_bandit(q, Xte)),
                                   ("supervised (logistic regression)", sup.predict(Xte)),
                                   ("persistent baseline", (ste == 1).astype(np.int64))):
                    frames.append(per_cluster_report(yte, pred, cte, name).assign(strategy=strat))
            pd.concat(frames).to_csv(f, index=False)
            pd.DataFrame(hist).to_csv(self.p("results", "bandit_training.csv"), index=False)
        self.a["classifier_table"] = pd.read_csv(f)
        return self.a["classifier_table"]

    # -------------------------------------------------------------- figures (visual examples)
    def visualize(self, strategy: str = "attack_flow", episode: int | None = None, gif: bool = True):
        """Partition map + SIR snapshots (+ GIF) for one episode. Saved to results/figures/."""
        from ..viz.sir_network import animate, pick_episode, plot_partitions, plot_snapshots
        self._req("states", "local_sir")
        g, P = self.a["graph"], self.a["P"]
        si = self.a["strategies"].index(strategy)
        ep = pick_episode(self.a["states"][si]) if episode is None else int(episode)
        inf = pd.read_csv(self.p("sir", "infection_log.csv"))
        inf = inf[(inf.strategy == strategy) & (inf.episode == ep)]
        seeds = np.load(self.p("sir", "states.npz"))["seeds"][si, ep]
        seeds = seeds[seeds >= 0]
        out = self.p("results", "figures")
        out.mkdir(parents=True, exist_ok=True)
        figs = {"partitions": plot_partitions(g, P),
                "sir_snapshots": plot_snapshots(g, P, self.a["states"][si, ep], inf, seeds=seeds,
                                                title=f"Local SIR per cluster - seed strategy '{strategy}', episode {ep}")}
        for name, fig in figs.items():
            fig.savefig(out / f"{name}_{strategy}_ep{ep}.png" if name != "partitions" else out / "partitions.png",
                        dpi=150, bbox_inches="tight")
        anim = None
        if gif:
            anim = animate(g, P, self.a["states"][si, ep], inf, seeds=seeds,
                           title=f"Local SIR - '{strategy}', episode {ep}")
            anim.save(out / f"sir_{strategy}_ep{ep}.gif", writer="pillow", dpi=90)
        self.log(f"[visualize] {strategy} episode {ep}: figures in {out}")
        return figs, anim

    def run(self, stages=None):
        for s in stages or STAGES:
            t0 = time.time()
            getattr(self, s)()
            self.log(f"--- stage {s} done ({time.time() - t0:.1f}s)")
        return self
