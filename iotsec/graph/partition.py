"""Weighted k-way partitioning (Sec 3.3) and the boundary-edge table E_B (Sec 3.3.2).

Backends
- pymetis  : METIS multilevel k-way (Karypis & Kumar). Used on Colab/Linux.
- fallback : pure-python greedy graph growing + boundary refinement with the gain of Eq. 3.8
             (single-level; equivalent in spirit to METIS without coarsening, which on ~100-1000 node
             graphs barely coarsens anyway). Used where pymetis cannot be installed. Recorded in results.
Comparison arms (sensitivity experiment): random balanced, address/subnet-order blocks.
"""
from __future__ import annotations

import ipaddress
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .build import HostGraph


@dataclass
class Partition:
    part: np.ndarray            # (N,) partition id per node
    k: int
    method: str
    backend: str
    info: dict = field(default_factory=dict)

    def boundary_mask(self, g: HostGraph) -> np.ndarray:
        return self.part[g.src] != self.part[g.dst]

    def boundary_table(self, g: HostGraph) -> pd.DataFrame:
        b = np.flatnonzero(self.boundary_mask(g))
        return pd.DataFrame({"eid": b, "src": g.src[b], "dst": g.dst[b], "p_src": self.part[g.src[b]],
                             "p_dst": self.part[g.dst[b]], "flows": g.flows[b]})


# ---------------------------------------------------------------- undirected weighted graph (Eq. 3.3-3.4)
def undirected_weights(g: HostGraph, scale: float = 100.0):
    """-> (u, v, F_uv, w_uv) for unordered pairs u<v with F_uv = F_u->v + F_v->u."""
    a, b = np.minimum(g.src, g.dst), np.maximum(g.src, g.dst)
    df = pd.DataFrame({"u": a, "v": b, "F": g.flows}).groupby(["u", "v"], as_index=False)["F"].sum()
    u, v, F = df["u"].to_numpy(), df["v"].to_numpy(), df["F"].to_numpy()
    w = np.maximum(1, np.round(scale * np.log1p(F))).astype(np.int64)
    return u, v, F, w


def to_csr(n: int, u: np.ndarray, v: np.ndarray, w: np.ndarray):
    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    ww = np.concatenate([w, w])
    order = np.lexsort((cols, rows))
    rows, cols, ww = rows[order], cols[order], ww[order]
    xadj = np.zeros(n + 1, dtype=np.int64)
    np.add.at(xadj, rows + 1, 1)
    return np.cumsum(xadj), cols.astype(np.int64), ww.astype(np.int64)


def weighted_cut(part: np.ndarray, u, v, w) -> int:
    return int(w[part[u] != part[v]].sum())  # Eq. 3.5


# ---------------------------------------------------------------- backends
def _pymetis(n, k, xadj, adjncy, eweights, ufactor, seed):
    import pymetis
    kwargs = dict(xadj=xadj.tolist(), adjncy=adjncy.tolist(), eweights=eweights.tolist())
    try:
        opts = pymetis.Options(ufactor=int(ufactor), seed=int(seed))
        _, membership = pymetis.part_graph(k, options=opts, **kwargs)
    except (AttributeError, TypeError):
        _, membership = pymetis.part_graph(k, **kwargs)
    return np.asarray(membership, dtype=np.int64)


def _fallback(n, k, xadj, adjncy, eweights, ufactor, seed, max_passes=30):
    rng = np.random.default_rng(seed)
    cap = math.ceil(n / k * (1 + ufactor / 1000.0))
    floor = max(1, math.floor(n / k * (1 - ufactor / 1000.0)) - 1)
    wdeg = np.zeros(n)
    np.add.at(wdeg, np.repeat(np.arange(n), np.diff(xadj)), eweights)
    nbrs = [adjncy[xadj[i]:xadj[i + 1]] for i in range(n)]
    nw = [eweights[xadj[i]:xadj[i + 1]] for i in range(n)]

    # --- seeds: highest weighted degree, then farthest-first by BFS hops
    def bfs(srcs):
        dist = np.full(n, np.inf)
        frontier = list(srcs)
        dist[frontier] = 0
        while frontier:
            nxt = []
            for x in frontier:
                for y in nbrs[x]:
                    if dist[y] == np.inf:
                        dist[y] = dist[x] + 1
                        nxt.append(y)
            frontier = nxt
        return dist

    seeds = [int(np.argmax(wdeg))]
    while len(seeds) < k:
        d = bfs(seeds)
        d[np.isinf(d)] = 1e9 + rng.random(np.isinf(d).sum())
        d[seeds] = -1
        seeds.append(int(np.argmax(d + rng.random(n) * 1e-3)))

    # --- greedy region growing: each part absorbs its most strongly connected frontier node
    part = np.full(n, -1, dtype=np.int64)
    sizes = np.zeros(k, dtype=np.int64)
    conn = np.zeros((k, n))
    for p, s in enumerate(seeds):
        part[s] = p
        sizes[p] = 1
        conn[p, nbrs[s]] += nw[s]
    target = math.ceil(n / k)
    while (part < 0).any():
        progressed = False
        for p in np.argsort(sizes):
            if sizes[p] >= target:
                continue
            c = np.where(part < 0, conn[p], -1)
            x = int(np.argmax(c))
            if c[x] <= 0:
                continue
            part[x] = p
            sizes[p] += 1
            conn[p, nbrs[x]] += nw[x]
            progressed = True
        if not progressed:  # disconnected leftovers or all parts at target: fill the smallest part
            x = int(np.flatnonzero(part < 0)[0])
            p = int(np.argmin(sizes))
            part[x] = p
            sizes[p] += 1
            conn[p, nbrs[x]] += nw[x]

    # --- refinement: move boundary vertices with positive gain (Eq. 3.8) under the balance constraint
    for _ in range(max_passes):
        moved = 0
        for x in rng.permutation(n):
            if len(nbrs[x]) == 0:
                continue
            own = part[x]
            c = np.zeros(k)
            np.add.at(c, part[nbrs[x]], nw[x])
            gain = c - c[own]
            gain[own] = 0
            gain[sizes >= cap] = -np.inf
            j = int(np.argmax(gain))
            if gain[j] > 0 and sizes[own] > floor:
                part[x] = j
                sizes[own] -= 1
                sizes[j] += 1
                moved += 1
        if moved == 0:
            break
    return part


def _have_pymetis() -> bool:
    try:
        import pymetis  # noqa: F401
        return True
    except ImportError:
        return False


def resolve_k(cfg: dict, n: int) -> int:
    pc = cfg["partition"]
    k = pc["k"]
    if k == "auto" or k is None:
        k = int(round(n / float(pc["target_part_size"])))
        k = int(np.clip(k, int(pc["k_min"]), int(pc["k_max"])))
    return int(min(int(k), n))


def _ip_sort_key(name: str):
    try:
        return (0, int(ipaddress.ip_address(name)))
    except ValueError:
        return (1, name)


def partition_graph(g: HostGraph, cfg: dict, k: int | None = None, method: str | None = None,
                    seed: int | None = None) -> Partition:
    pc = cfg["partition"]
    method = method or pc["method"]
    k = k or resolve_k(cfg, g.n)
    seed = cfg["seed"] if seed is None else seed
    u, v, F, w = undirected_weights(g, cfg["graph"]["weight_scale"])
    backend = method
    if method == "metis":
        xadj, adjncy, ew = to_csr(g.n, u, v, w)
        backend = pc["backend"]
        if backend == "auto":
            backend = "pymetis" if _have_pymetis() else "fallback"
        fn = _pymetis if backend == "pymetis" else _fallback
        part = fn(g.n, k, xadj, adjncy, ew, pc["ufactor"], seed)
    elif method == "random":
        rng = np.random.default_rng(seed)
        part = np.empty(g.n, dtype=np.int64)
        part[rng.permutation(g.n)] = np.arange(g.n) % k
    elif method == "subnet":
        order = sorted(range(g.n), key=lambda i: _ip_sort_key(str(g.names[i])))
        part = np.empty(g.n, dtype=np.int64)
        part[order] = (np.arange(g.n) * k) // g.n  # address-order contiguous blocks
    else:
        raise ValueError(method)
    # relabel to 0..k'-1 (drop empty parts)
    _, part = np.unique(part, return_inverse=True)
    P = Partition(part=part.astype(np.int64), k=int(part.max() + 1), method=method, backend=backend)
    P.info = partition_report(g, P, u, v, F, w)
    return P


def partition_report(g: HostGraph, P: Partition, u=None, v=None, F=None, w=None) -> dict:
    if u is None:
        u, v, F, w = undirected_weights(g)
    sizes = np.bincount(P.part, minlength=P.k)
    bmask = P.boundary_mask(g)
    cut_mask = P.part[u] != P.part[v]
    # internal connectivity: fraction of nodes per part with at least one intra-part edge
    intra = ~bmask
    has_intra = np.zeros(g.n, bool)
    has_intra[g.src[intra]] = True
    has_intra[g.dst[intra]] = True
    return {
        "k": P.k, "method": P.method, "backend": P.backend, "sizes": sizes.tolist(),
        "balance": float(sizes.max() / (g.n / P.k)),
        "weighted_cut": int(w[cut_mask].sum()), "weighted_total": int(w.sum()),
        "cut_pairs": int(cut_mask.sum()), "boundary_edges_directed": int(bmask.sum()),
        "cut_flow_share": float(F[cut_mask].sum() / max(F.sum(), 1)),
        "boundary_nodes": int(np.unique(np.concatenate([g.src[bmask], g.dst[bmask]])).size),
        "nodes_without_intra_edge": int((~has_intra).sum()),
    }


def k_sweep(g: HostGraph, cfg: dict, ks: list[int] | None = None, method: str = "metis") -> pd.DataFrame:
    rows = []
    for k in ks or cfg["partition"]["k_sweep"]:
        if k > g.n:
            continue
        r = partition_graph(g, cfg, k=k, method=method).info
        r = {"k_requested": k} | {kk: vv for kk, vv in r.items() if kk != "sizes"} | {"min_size": min(r["sizes"]),
                                                               "max_size": max(r["sizes"])}
        rows.append(r)
    return pd.DataFrame(rows)
