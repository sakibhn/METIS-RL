"""One streaming pass over all flow files (Sec 3.2 / 4.1).

Produces (cached in work_dir/ingest/):
- edges.parquet  : directed edge table aggregated over ALL flows (Eq. 3.1-3.2)
- pool_attack.parquet / pool_normal.parquet : uniform reservoir samples of flow features (emission model)
- summary.json   : row counts, label/category distribution, per-file stats

Memory stays O(#edges + pool size) regardless of dataset size, so the full 73M-row BoT-IoT works.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..config import ingest_path, save_json
from .loader import iter_chunks, list_files
from .schema import FLOW_FEATS, N_PROTO

PORT_BUCKETS = ["scan", "p80", "p443", "p53", "other", "none"]


def _port_bucket(dport: pd.Series, scan_ports: list[int]) -> np.ndarray:
    d = dport.to_numpy()
    b = np.full(len(d), 4, dtype=np.int8)  # other
    b[np.isin(d, scan_ports)] = 0
    b[d == 80] = 1
    b[d == 443] = 2
    b[d == 53] = 3
    b[d < 0] = 5
    return b


def _chunk_edges(ch: pd.DataFrame, scan_ports: list[int]) -> pd.DataFrame:
    df = pd.DataFrame({
        "src": ch["src"].to_numpy(), "dst": ch["dst"].to_numpy(),
        "flows": 1, "pkts": ch["pkts"].to_numpy(), "bytes": ch["bytes"].to_numpy(),
        "attack_flows": ch["label"].to_numpy().astype(np.int64),
        "t_first": ch["ts"].to_numpy(), "t_last": ch["te"].to_numpy(),
    })
    pc = ch["proto_code"].to_numpy()
    for i in range(N_PROTO):
        df[f"proto_{i}"] = (pc == i).astype(np.int64)
    pb = _port_bucket(ch["dport"], scan_ports)
    for i, name in enumerate(PORT_BUCKETS):
        df[f"port_{name}"] = (pb == i).astype(np.int64)
    return _reduce(df)


def _reduce(df: pd.DataFrame) -> pd.DataFrame:
    sums = {c: "sum" for c in df.columns if c not in ("src", "dst", "t_first", "t_last")}
    sums.update({"t_first": "min", "t_last": "max"})
    return df.groupby(["src", "dst"], sort=False, as_index=False).agg(sums)


class Reservoir:
    """Exact uniform sample of size n over a stream: keep the n rows with the largest random keys."""

    def __init__(self, n: int, rng: np.random.Generator):
        self.n, self.rng, self.df = n, rng, None

    def add(self, rows: pd.DataFrame) -> None:
        if len(rows) == 0 or self.n <= 0:
            return
        rows = rows.assign(_key=self.rng.random(len(rows)))
        if len(rows) > self.n:
            rows = rows.nlargest(self.n, "_key")
        self.df = rows if self.df is None else pd.concat([self.df, rows], ignore_index=True)
        if len(self.df) > self.n:
            self.df = self.df.nlargest(self.n, "_key").reset_index(drop=True)

    def result(self) -> pd.DataFrame:
        if self.df is None:
            return pd.DataFrame(columns=FLOW_FEATS + ["category", "subcategory", "src"])
        return self.df.drop(columns="_key").reset_index(drop=True)


def ingest(cfg: dict, force: bool = False, verbose: bool = True) -> dict:
    out_dir = ingest_path(cfg)
    done = out_dir / "summary.json"
    if done.exists() and not force:
        if verbose:
            print(f"[ingest] cached -> {out_dir}")
        return load_ingest(cfg)

    rng = np.random.default_rng(cfg["seed"])
    scan_ports = list(cfg["data"]["scan_ports"])
    res_att = Reservoir(int(cfg["data"]["pool_size_attack"]), rng)
    res_nor = Reservoir(int(cfg["data"]["pool_size_normal"]), rng)
    partials, edges = [], None
    n_rows, n_att, cats, per_file = 0, 0, {}, {}
    t0 = time.time()
    files = list_files(cfg)
    for name, ch in iter_chunks(cfg, files):
        n_rows += len(ch)
        n_att += int(ch["label"].sum())
        per_file[name] = per_file.get(name, 0) + len(ch)
        for k, v in ch["category"].value_counts().items():
            cats[k] = cats.get(k, 0) + int(v)
        partials.append(_chunk_edges(ch, scan_ports))
        if len(partials) >= 16:
            edges = _reduce(pd.concat(([edges] if edges is not None else []) + partials, ignore_index=True))
            partials = []
        keep = FLOW_FEATS + ["category", "subcategory", "src"]
        res_att.add(ch.loc[ch["label"] == 1, keep])
        res_nor.add(ch.loc[ch["label"] == 0, keep])
        if verbose:
            print(f"\r[ingest] {name}: {n_rows:,} rows, {time.time() - t0:.0f}s", end="")
    if partials:
        edges = _reduce(pd.concat(([edges] if edges is not None else []) + partials, ignore_index=True))
    if verbose:
        print()
    edges = edges[edges["src"] != edges["dst"]].reset_index(drop=True)  # self-loops carry no spread
    edges.to_parquet(out_dir / "edges.parquet", index=False)
    pa, pn = res_att.result(), res_nor.result()
    pa.to_parquet(out_dir / "pool_attack.parquet", index=False)
    pn.to_parquet(out_dir / "pool_normal.parquet", index=False)
    summary = {
        "files": files, "rows": n_rows, "attack_rows": n_att, "normal_rows": n_rows - n_att,
        "categories": cats, "rows_per_file": per_file, "n_edges": len(edges),
        "n_nodes": int(pd.unique(pd.concat([edges["src"], edges["dst"]])).size),
        "pool_attack": len(pa), "pool_normal": len(pn), "seconds": round(time.time() - t0, 1),
    }
    save_json(summary, done)
    if verbose:
        print(f"[ingest] rows={n_rows:,} attack={n_att:,} nodes={summary['n_nodes']} edges={len(edges)} "
              f"pool_attack={len(pa)} pool_normal={len(pn)}")
        if 0 < int(cfg["data"]["pool_size_normal"]) and len(pn) < 1000:
            print(f"[ingest] WARNING: only {len(pn)} normal flows in the data; the emission model resamples them.")
    return load_ingest(cfg)


def load_ingest(cfg: dict) -> dict:
    from ..config import load_json
    d = ingest_path(cfg)
    return {
        "edges": pd.read_parquet(d / "edges.parquet"),
        "pool_attack": pd.read_parquet(d / "pool_attack.parquet"),
        "pool_normal": pd.read_parquet(d / "pool_normal.parquet"),
        "summary": load_json(d / "summary.json"),
    }
