"""Directed, flow-weighted host graph (Sec 3.2) and the overlay fallback topology (CLAUDE.md §9).

Nodes = hosts (IPs), directed edge (u,v) iff at least one flow u->v (Eq. 3.1-3.2).
If the real graph is too small / hub+leaves (BoT-IoT 5%: 93 hosts, 156 edges), `topology=overlay`
lays real per-edge traffic (flows, packets, bytes, attack share, protocol/port mix sampled jointly
from real edges) onto a synthetic scale-free topology. Which topology was used is recorded in meta.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

from ..config import load_json, save_json, work_path

EDGE_HIST_COLS = [f"proto_{i}" for i in range(5)] + [f"port_{n}" for n in
                                                     ["scan", "p80", "p443", "p53", "other", "none"]]
STATIC_FEATURE_NAMES = ["in_deg", "out_deg", "n_neighbors", "in_flows", "out_flows", "in_pkts",
                        "out_pkts", "in_bytes", "out_bytes"]


@dataclass
class HostGraph:
    names: np.ndarray           # (N,) host identifiers (IP or overlay name)
    src: np.ndarray             # (E,) int64
    dst: np.ndarray             # (E,) int64
    flows: np.ndarray           # (E,) float64  F_{u->v}
    pkts: np.ndarray
    bytes: np.ndarray
    attack_flows: np.ndarray
    edge_hist: np.ndarray       # (E, 11) protocol + port-bucket counts
    origin: str                 # dataset | overlay
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.names)

    @property
    def m(self) -> int:
        return len(self.src)

    def static_features(self) -> np.ndarray:
        """9 static node features (Sec 4.1.1), log1p-transformed. (N, 9) float32"""
        N = self.n
        f = np.zeros((N, 9), dtype=np.float64)
        np.add.at(f[:, 0], self.dst, 1)
        np.add.at(f[:, 1], self.src, 1)
        und = set(zip(np.minimum(self.src, self.dst), np.maximum(self.src, self.dst)))
        if und:
            a = np.array(list(und))
            np.add.at(f[:, 2], a[:, 0], 1)
            np.add.at(f[:, 2], a[:, 1], 1)
        for col, arr in ((3, self.flows), (5, self.pkts), (7, self.bytes)):
            np.add.at(f[:, col], self.dst, arr)
            np.add.at(f[:, col + 1], self.src, arr)
        return np.log1p(f).astype(np.float32)

    def edge_frame(self) -> pd.DataFrame:
        df = pd.DataFrame({"src": self.src, "dst": self.dst, "flows": self.flows, "pkts": self.pkts,
                           "bytes": self.bytes, "attack_flows": self.attack_flows})
        for i, c in enumerate(EDGE_HIST_COLS):
            df[c] = self.edge_hist[:, i]
        return df

    def save(self, path) -> None:
        np.savez_compressed(path, names=self.names.astype(str), src=self.src, dst=self.dst, flows=self.flows,
                            pkts=self.pkts, bytes=self.bytes, attack_flows=self.attack_flows,
                            edge_hist=self.edge_hist, origin=self.origin)

    @staticmethod
    def load(path, meta=None) -> "HostGraph":
        z = np.load(path, allow_pickle=False)
        return HostGraph(z["names"], z["src"], z["dst"], z["flows"], z["pkts"], z["bytes"],
                         z["attack_flows"], z["edge_hist"], str(z["origin"]), meta or {})


def from_edge_table(edges: pd.DataFrame) -> HostGraph:
    names = np.array(sorted(pd.unique(pd.concat([edges["src"], edges["dst"]]))))  # global id = sorted name
    idx = {n: i for i, n in enumerate(names)}
    e = edges.sort_values(["src", "dst"]).reset_index(drop=True)
    return HostGraph(
        names=names,
        src=e["src"].map(idx).to_numpy(np.int64), dst=e["dst"].map(idx).to_numpy(np.int64),
        flows=e["flows"].to_numpy(np.float64), pkts=e["pkts"].to_numpy(np.float64),
        bytes=e["bytes"].to_numpy(np.float64), attack_flows=e["attack_flows"].to_numpy(np.float64),
        edge_hist=e[EDGE_HIST_COLS].to_numpy(np.float64), origin="dataset")


def overlay_graph(real: HostGraph, cfg: dict, rng: np.random.Generator) -> HostGraph:
    oc = cfg["graph"]["overlay"]
    n = int(oc["n"])
    seed = int(rng.integers(2**31))
    if oc["model"] == "powerlaw_cluster":
        g = nx.powerlaw_cluster_graph(n, int(oc["m"]), float(oc["p_triangle"]), seed=seed)
    else:
        g = nx.barabasi_albert_graph(n, int(oc["m"]), seed=seed)
    und = np.array(list(g.edges()), dtype=np.int64)
    pairs = []
    for a, b in und:
        if rng.random() < float(oc["p_bidirectional"]):
            pairs += [(a, b), (b, a)]
        else:
            pairs.append((a, b) if rng.random() < 0.5 else (b, a))
    pairs = np.array(pairs, dtype=np.int64)
    # sample real edge "traffic profiles" jointly (flows, pkts, bytes, attack share, proto/port mix)
    pick = rng.integers(0, real.m, size=len(pairs))
    names = np.array([f"10.{i // 65536}.{(i // 256) % 256}.{i % 256}" for i in range(n)])
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    pairs, pick = pairs[order], pick[order]
    return HostGraph(names=names, src=pairs[:, 0], dst=pairs[:, 1], flows=real.flows[pick].copy(),
                     pkts=real.pkts[pick].copy(), bytes=real.bytes[pick].copy(),
                     attack_flows=real.attack_flows[pick].copy(), edge_hist=real.edge_hist[pick].copy(),
                     origin="overlay", meta={"overlay": dict(oc), "overlay_seed": seed})


def graph_stats(g: HostGraph) -> dict:
    deg_in = np.bincount(g.dst, minlength=g.n)
    deg_out = np.bincount(g.src, minlength=g.n)
    deg = deg_in + deg_out
    leaves = int((deg <= 1).sum())
    top = np.sort(deg)[::-1]
    hub_share = float(top[: max(1, g.n // 20)].sum() / max(1, deg.sum()))  # share of degree on top 5% nodes
    return {
        "nodes": g.n, "edges": g.m, "origin": g.origin,
        "deg_mean": float(deg.mean()), "deg_median": float(np.median(deg)), "deg_max": int(deg.max()),
        "in_deg_max": int(deg_in.max()), "out_deg_max": int(deg_out.max()),
        "leaves(deg<=1)": leaves, "leaf_frac": leaves / g.n, "hub_share_top5pct": hub_share,
        "isolated": int((deg == 0).sum()),
        "attack_edges": int((g.attack_flows > 0).sum()),
        "attack_sources": int(np.unique(g.src[g.attack_flows > 0]).size),
        "flows_total": float(g.flows.sum()),
    }


def needs_overlay(stats: dict, cfg: dict) -> tuple[bool, str]:
    if stats["nodes"] < int(cfg["graph"]["min_nodes"]):
        return True, f"|V|={stats['nodes']} < graph.min_nodes={cfg['graph']['min_nodes']}"
    if stats["leaf_frac"] > 0.6 and stats["hub_share_top5pct"] > 0.4:
        return True, "hub+leaves structure (leaf_frac>0.6, top-5% nodes hold >40% of degree)"
    return False, "real graph is large enough"


def build_graph(cfg: dict, edges: pd.DataFrame, force: bool = False, verbose: bool = True) -> HostGraph:
    d = work_path(cfg, "graph", mkdir=True)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "graph.npz").exists() and not force:
        g = HostGraph.load(d / "graph.npz", meta=load_json(d / "meta.json"))
        if verbose:
            print(f"[graph] cached: {g.origin} |V|={g.n} |E|={g.m}")
        return g
    rng = np.random.default_rng(cfg["seed"] + 1)
    real = from_edge_table(edges)
    real.save(d / "real_graph.npz")
    rs = graph_stats(real)
    topo = cfg["graph"]["topology"]
    reason = f"graph.topology={topo}"
    if topo == "auto":
        use_overlay, reason = needs_overlay(rs, cfg)
        topo = "overlay" if use_overlay else "dataset"
    g = overlay_graph(real, cfg, rng) if topo == "overlay" else real
    g.meta.update({"topology": topo, "reason": reason, "real_stats": rs, "stats": graph_stats(g)})
    g.save(d / "graph.npz")
    save_json(g.meta, d / "meta.json")
    if verbose:
        print(f"[graph] real: |V|={rs['nodes']} |E|={rs['edges']} leaf_frac={rs['leaf_frac']:.2f} "
              f"attack_sources={rs['attack_sources']}")
        print(f"[graph] using {topo} topology ({reason}): |V|={g.n} |E|={g.m}")
    return g
