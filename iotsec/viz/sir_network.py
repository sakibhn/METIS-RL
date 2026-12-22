"""Visual examples for the thesis (instructor request): the partitioned IoT graph and the local SIR
propagation drawn on it.

- Nodes are placed cluster by cluster (spring layout inside each cluster, clusters on a circle), each
  cluster on a light background with its id, so METIS partitions are visible.
- Intra-cluster edges: thin gray arrows. Boundary (cut) edges: dashed. In the SIR views, edges that
  transmitted the infection in that step are drawn as thick red arrows.
- Node state uses colour AND marker shape (S = blue circle, I = red triangle, R = green square), so it
  stays readable for colour-blind readers and in grayscale print. Palette validated with the dataviz
  validator (all pairs pass).
"""
from __future__ import annotations

import numpy as np

STATE_STYLE = {0: ("Susceptible", "#257de0", "o"), 1: ("Infected", "#ec4647", "^"), 2: ("Recovered", "#008a17", "s")}
EDGE_GRAY, BOUNDARY_GRAY, TEXT = "#b5b5b5", "#7a7a7a", "#333333"
CLUSTER_BG, CLUSTER_EDGE = "#f3f3f3", "#d0d0d0"


def cluster_layout(g, P, seed: int = 0):
    """Per cluster: nodes WITH intra-cluster edges get a spring layout in the middle, nodes WITHOUT intra-cluster
    edges (they only talk across partitions) sit on an outer ring. Clusters are placed on a circle.
    -> (N, 2) positions, centres (K, 2), radii (K,)"""
    import networkx as nx
    K = P.k
    intra = P.part[g.src] == P.part[g.dst]
    local = {}
    radii = np.zeros(K)
    for c in range(K):
        nodes = np.flatnonzero(P.part == c)
        m = intra & (P.part[g.src] == c)
        conn = np.unique(np.concatenate([g.src[m], g.dst[m]])) if m.any() else np.zeros(0, int)
        iso = np.setdiff1d(nodes, conn)
        xy = {}
        r_in = 0.0
        if len(conn):
            G = nx.Graph()
            G.add_nodes_from(conn.tolist())
            G.add_edges_from(zip(g.src[m].tolist(), g.dst[m].tolist()))
            r_in = 0.45 + 0.22 * np.sqrt(len(conn))
            lay = (nx.kamada_kawai_layout(G, scale=r_in) if len(conn) > 2
                   else nx.spring_layout(G, seed=seed, scale=r_in))
            xy.update(lay)
        r_out = r_in + 0.45 if len(conn) else 0.3 + 0.05 * len(iso)
        for i, v in enumerate(iso):
            a = 2 * np.pi * i / max(len(iso), 1)
            xy[v] = np.array([r_out * np.cos(a), r_out * np.sin(a)])
        local[c] = xy
        radii[c] = max(r_out if len(iso) else r_in, 0.3) + 0.3
    R = radii.max()
    spacing = (2.6 * R / (2 * np.sin(np.pi / K))) if K > 1 else 0.0
    ang = np.linspace(0, 2 * np.pi, K, endpoint=False) + np.pi / 2
    centres = spacing * np.column_stack([np.cos(ang), np.sin(ang)])
    pos = np.zeros((g.n, 2))
    for c in range(K):
        for v, xy in local[c].items():
            pos[v] = centres[c] + xy
    return pos, centres, radii


def _rgba(hex_color, alpha):
    from matplotlib.colors import to_rgba
    return to_rgba(hex_color, alpha)


def _base(ax, g, P, pos, centres, radii, highlight_eids=(), draw_edges=True, boundary_alpha=1.0):
    import matplotlib.patches as mp
    ax.set_aspect("equal")
    ax.axis("off")
    for c in range(P.k):
        ax.add_patch(mp.Circle(centres[c], radii[c], facecolor=CLUSTER_BG, edgecolor=CLUSTER_EDGE, lw=1, zorder=0))
        ax.text(centres[c][0], centres[c][1] + radii[c] + 0.12, f"Cluster {c} ({int((P.part == c).sum())} nodes)",
                ha="center", va="bottom", fontsize=8, color=TEXT)
    if not draw_edges:
        return
    cut = P.part[g.src] != P.part[g.dst]
    hl = set(int(e) for e in highlight_eids)
    for e in range(g.m):
        if e in hl:
            continue
        a, b = pos[g.src[e]], pos[g.dst[e]]
        ax.annotate("", xy=b, xytext=a, zorder=1,
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=6, lw=0.8 if cut[e] else 0.7,
                                    color=_rgba(BOUNDARY_GRAY, boundary_alpha) if cut[e] else EDGE_GRAY,
                                    linestyle=(0, (3, 2)) if cut[e] else "-", shrinkA=4, shrinkB=4))
    for e in hl:
        a, b = pos[g.src[e]], pos[g.dst[e]]
        ax.annotate("", xy=b, xytext=a, zorder=3,
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=12, lw=2.2, color=STATE_STYLE[1][1],
                                    shrinkA=5, shrinkB=5))


def _nodes(ax, pos, state, size=38):
    for s, (name, col, mk) in STATE_STYLE.items():
        idx = np.flatnonzero(state == s)
        if len(idx):
            ax.scatter(pos[idx, 0], pos[idx, 1], s=size * (1.6 if s == 1 else 1), c=col, marker=mk,
                       edgecolors="white", linewidths=0.8, zorder=4, label=name)


def legend(fig, extra_transmission=True, states=True):
    from matplotlib.lines import Line2D
    if states:
        h = [Line2D([], [], marker=mk, ls="", color=col, markeredgecolor="white", markersize=8, label=name)
             for name, col, mk in STATE_STYLE.values()]
    else:
        h = [Line2D([], [], marker="o", ls="", color="#555555", markeredgecolor="white", markersize=8,
                    label="host (size ~ degree)")]
    h += [Line2D([], [], color=EDGE_GRAY, lw=1, label="intra-cluster edge"),
          Line2D([], [], color=BOUNDARY_GRAY, lw=1, ls=(0, (3, 2)), label="boundary (cut) edge")]
    if extra_transmission:
        h.append(Line2D([], [], color=STATE_STYLE[1][1], lw=2.2, label="transmission in this step"))
    fig.legend(handles=h, loc="lower center", ncol=len(h), frameon=False, fontsize=8)


def edge_ids(g, pairs):
    """(src, dst) pairs -> edge ids (edges are sorted by src, dst)."""
    keys = g.src * g.n + g.dst
    q = np.array([s * g.n + d for s, d in pairs], dtype=np.int64)
    if len(q) == 0:
        return np.zeros(0, np.int64)
    pos = np.searchsorted(keys, q)
    return pos[(pos < len(keys)) & (keys[np.minimum(pos, len(keys) - 1)] == q)]


def plot_partitions(g, P, title="METIS partitions of the IoT communication graph", label_top=5):
    import matplotlib.pyplot as plt
    pos, centres, radii = cluster_layout(g, P)
    fig, ax = plt.subplots(figsize=(9, 8))
    _base(ax, g, P, pos, centres, radii)
    deg = np.bincount(g.src, minlength=g.n) + np.bincount(g.dst, minlength=g.n)
    ax.scatter(pos[:, 0], pos[:, 1], s=18 + 9 * np.sqrt(deg), c="#555555", edgecolors="white", lw=0.6, zorder=4)
    top = np.argsort(-deg)[:label_top]  # number the busiest hosts, list their IPs in a box (no overlapping labels)
    for i, v in enumerate(top, 1):
        ax.text(pos[v, 0], pos[v, 1], str(i), fontsize=7, ha="center", va="center", color="white",
                fontweight="bold", zorder=6)
    lines = [f"{i}. {g.names[v]} (degree {deg[v]})" for i, v in enumerate(top, 1)]
    ax.text(0.99, 0.99, "\n".join(["busiest hosts"] + lines),
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color=TEXT,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=CLUSTER_EDGE))
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    legend(fig, extra_transmission=False, states=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def pick_episode(states_strategy: np.ndarray) -> int:
    """Episode with the largest number of ever-infected nodes (most illustrative)."""
    return int(np.argmax((states_strategy == 1).any(1).sum(1)))


def plot_snapshots(g, P, states_episode, infections_episode, times=(0, 1, 2, 4, 8, 20), title="", seeds=()):
    """Small multiples of one episode. infections_episode: DataFrame with columns t, src, dst."""
    import matplotlib.pyplot as plt
    pos, centres, radii = cluster_layout(g, P)
    cols = 3
    rows = int(np.ceil(len(times) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.9 * rows))
    for ax, t in zip(np.ravel(axes), times):
        ev = infections_episode[infections_episode.t == t] if t > 0 else infections_episode.iloc[0:0]
        _base(ax, g, P, pos, centres, radii, highlight_eids=edge_ids(g, zip(ev.src, ev.dst)), boundary_alpha=0.25)
        st = states_episode[t]
        _nodes(ax, pos, st)
        for v in seeds:
            ax.text(pos[v, 0], pos[v, 1] - 0.24, f"seed {g.names[v]}", fontsize=6.5, ha="center", va="top", color=TEXT,
                    zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        n_s, n_i, n_r = (st == 0).sum(), (st == 1).sum(), (st == 2).sum()
        ax.set_title(f"t = {t}   S {n_s} · I {n_i} · R {n_r}", loc="left", fontsize=10, color=TEXT)
    for ax in np.ravel(axes)[len(times):]:
        ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT)
    legend(fig)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    return fig


def animate(g, P, states_episode, infections_episode, title="", seeds=(), interval_ms=700):
    """Matplotlib animation over all steps; save with .save('x.gif', writer='pillow') or show with to_jshtml()."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    pos, centres, radii = cluster_layout(g, P)
    fig, ax = plt.subplots(figsize=(8.5, 8))
    legend(fig)

    def frame(t):
        ax.clear()
        ev = infections_episode[infections_episode.t == t] if t > 0 else infections_episode.iloc[0:0]
        _base(ax, g, P, pos, centres, radii, highlight_eids=edge_ids(g, zip(ev.src, ev.dst)), boundary_alpha=0.25)
        st = states_episode[t]
        _nodes(ax, pos, st, size=46)
        for v in seeds:
            ax.text(pos[v, 0], pos[v, 1] - 0.24, f"seed {g.names[v]}", fontsize=7, ha="center", va="top", color=TEXT,
                    zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        ax.set_title(f"{title}\nt = {t}   S {(st == 0).sum()} · I {(st == 1).sum()} · R {(st == 2).sum()}",
                     loc="left", fontsize=10, color=TEXT)
        return []

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return FuncAnimation(fig, frame, frames=states_episode.shape[0], interval=interval_ms, blit=False)
