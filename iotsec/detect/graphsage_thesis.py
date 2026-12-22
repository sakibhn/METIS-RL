"""Local GraphSAGE — thesis Sec 3.5 and 4.1.1-4.1.4 (implemented as written).

Input per node and time step (Sec 4.1.1):  x_{v,t} = [ f_v || onehot(s_{v,t}) ]   (9 + 3 = 12)
  f_v = in-degree, out-degree, #unique neighbours, and log(1+x) of in/out flows, packets, bytes,
        all derived from the node's INTRA-cluster edges (constant over the SIR time series).
Two mean-aggregation layers, 32 units (Sec 4.1.2):
  m_v = sum_{u in N_in(v)} h_u / max(1, |N_in(v)|)   (zero vector when no incoming neighbour)
  h_v' = ReLU(W [h_v || m_v] + b)
A linear classifier on the 32-d embedding predicts s_{v,t+1} in {S, I, R}.
Training (Sec 4.1.3): per seed strategy, episodes split 60/20/20 (all steps of an episode in one split),
60 epochs, Adam lr 0.003, batches of 32 graphs, cross-entropy with class weights proportional to
1/sqrt(count) scaled to mean 1, model selection on validation macro-F1, persistence benchmark.
Embeddings (Sec 4.1.4): frozen model, second-layer output for node v at time t, labelled with the
node's simulated state at t+1.

NOTE (documented, not changed): the input contains the node's current simulated state, so the target
s_{t+1} is largely predictable from s_t alone; the persistence benchmark quantifies this.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from ..graph.build import HostGraph
from ..graph.partition import Partition

STATIC_NAMES = ["in_deg", "out_deg", "n_unique_neighbours", "log_in_flows", "log_out_flows",
                "log_in_pkts", "log_out_pkts", "log_in_bytes", "log_out_bytes"]


def intra_cluster_features(g: HostGraph, P: Partition) -> np.ndarray:
    """(N, 9) static features from intra-cluster edges only (Sec 4.1.1)."""
    m = P.part[g.src] == P.part[g.dst]
    s, d = g.src[m], g.dst[m]
    f = np.zeros((g.n, 9))
    np.add.at(f[:, 0], d, 1)
    np.add.at(f[:, 1], s, 1)
    pairs = np.unique(np.stack([np.minimum(s, d), np.maximum(s, d)], 1), axis=0) if m.any() else np.zeros((0, 2), int)
    np.add.at(f[:, 2], pairs[:, 0], 1)
    np.add.at(f[:, 2], pairs[:, 1], 1)
    for col, arr in ((3, g.flows[m]), (5, g.pkts[m]), (7, g.bytes[m])):
        np.add.at(f[:, col], d, arr)       # inflow
        np.add.at(f[:, col + 1], s, arr)   # outflow
    f[:, 3:] = np.log1p(f[:, 3:])          # log(1+x) on the traffic features only
    return f.astype(np.float32)


class SAGELayer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(2 * d_in, d_out)

    def forward(self, x, src, dst, inv_deg):
        m = torch.zeros_like(x).index_add_(0, dst, x[src]) * inv_deg
        return Fn.relu(self.lin(torch.cat([x, m], 1)))


class LocalGraphSAGE(nn.Module):
    def __init__(self, d_in=12, hidden=32, n_classes=3):
        super().__init__()
        self.l1, self.l2 = SAGELayer(d_in, hidden), SAGELayer(hidden, hidden)
        self.cls = nn.Linear(hidden, n_classes)

    def embed(self, x, src, dst, inv):
        return self.l2(self.l1(x, src, dst, inv), src, dst, inv)

    def forward(self, x, src, dst, inv):
        return self.cls(self.embed(x, src, dst, inv))


class SnapshotBatcher:
    """A snapshot (episode, t) = all clusters as disjoint graphs over their intra-cluster edges.
    One snapshot holds k graphs; `graphs_per_batch // k` snapshots make a batch of ~32 graphs."""

    def __init__(self, g: HostGraph, P: Partition, static: np.ndarray, states: np.ndarray, graphs_per_batch=32):
        m = P.part[g.src] == P.part[g.dst]
        self.src, self.dst, self.n = g.src[m], g.dst[m], g.n
        self.static, self.states = static, states          # states: (n_ep, T+1, N)
        self.snaps_per_batch = max(1, graphs_per_batch // P.k)
        self.eye = np.eye(3, dtype=np.float32)
        self._cache = {}

    def _edges(self, b):
        if b not in self._cache:
            off = (np.arange(b) * self.n)[:, None]
            s = torch.as_tensor((self.src[None] + off).ravel())
            d = torch.as_tensor((self.dst[None] + off).ravel())
            inv = (1.0 / torch.bincount(d, minlength=b * self.n).float().clamp(min=1)).unsqueeze(1)
            self._cache[b] = (s, d, inv)
        return self._cache[b]

    def batch(self, snaps: np.ndarray):
        """snaps: (B, 2) array of (episode, t). -> x, src, dst, inv, y(t+1), s(t)"""
        ep, t = snaps[:, 0], snaps[:, 1]
        st = self.states[ep, t]                                  # (B, N)
        x = np.concatenate([np.broadcast_to(self.static, (len(snaps),) + self.static.shape),
                            self.eye[st]], axis=2).reshape(-1, self.static.shape[1] + 3)
        y = self.states[ep, t + 1].reshape(-1)
        s, d, inv = self._edges(len(snaps))
        return torch.as_tensor(x), s, d, inv, torch.as_tensor(y.astype(np.int64)), st.reshape(-1)


def split_episodes(n_ep: int, seed: int) -> np.ndarray:
    """60/20/20 split of episode ids (random permutation with a documented seed)."""
    perm = np.random.default_rng(seed).permutation(n_ep)
    split = np.zeros(n_ep, dtype=np.int64)
    split[perm[int(0.6 * n_ep):int(0.8 * n_ep)]] = 1
    split[perm[int(0.8 * n_ep):]] = 2
    return split


def _snaps(episodes, T):
    return np.array([(e, t) for e in episodes for t in range(T)], dtype=np.int64)


def predict(model, batcher: SnapshotBatcher, snaps):
    model.eval()
    ys, ps, ss = [], [], []
    B = batcher.snaps_per_batch * 4
    with torch.no_grad():
        for i in range(0, len(snaps), B):
            x, s, d, inv, y, st = batcher.batch(snaps[i:i + B])
            ps.append(model(x, s, d, inv).argmax(1).numpy())
            ys.append(y.numpy())
            ss.append(st)
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(ss)


def transition_metrics(y_next, pred, s_now) -> dict:
    """accuracy, balanced accuracy, macro-F1, and TPR / false-alarm rate for S->I and I->R (Sec 4.1.3)."""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    def rate(mask, hit):
        return float(hit[mask].mean()) if mask.any() else float("nan")
    out = {"accuracy": float(accuracy_score(y_next, pred)),
           "balanced_accuracy": float(balanced_accuracy_score(y_next, pred)),
           "macro_f1": float(f1_score(y_next, pred, average="macro", labels=[0, 1, 2], zero_division=0))}
    sS, sI = s_now == 0, s_now == 1
    out["S->I_TPR"] = rate(sS & (y_next == 1), pred == 1)
    out["S->I_false_alarm"] = rate(sS & (y_next != 1), pred == 1)
    out["I->R_TPR"] = rate(sI & (y_next == 2), pred == 2)
    out["I->R_false_alarm"] = rate(sI & (y_next != 2), pred == 2)
    out["n_S->I"] = int((sS & (y_next == 1)).sum())
    out["n_I->R"] = int((sI & (y_next == 2)).sum())
    return out


def train_local_graphsage(batcher: SnapshotBatcher, split: np.ndarray, cfg: dict, seed: int, verbose=True):
    gc = cfg["graphsage"]
    torch.manual_seed(seed)
    T = batcher.states.shape[1] - 1
    tr, va, te = (_snaps(np.flatnonzero(split == k), T) for k in (0, 1, 2))
    y_tr = batcher.states[tr[:, 0], tr[:, 1] + 1].reshape(-1)
    cnt = np.bincount(y_tr, minlength=3).astype(float)
    w = 1.0 / np.sqrt(np.maximum(cnt, 1))
    w = torch.as_tensor(w / w.mean(), dtype=torch.float32)
    model = LocalGraphSAGE(batcher.static.shape[1] + 3, int(gc["hidden"]))
    opt = torch.optim.Adam(model.parameters(), lr=float(gc["lr"]))
    rng = np.random.default_rng(seed)
    best, best_state, hist = -1.0, None, []
    from sklearn.metrics import f1_score
    for ep in range(int(gc["epochs"])):
        model.train()
        perm = tr[rng.permutation(len(tr))]
        losses = []
        for i in range(0, len(perm), batcher.snaps_per_batch):
            x, s, d, inv, y, _ = batcher.batch(perm[i:i + batcher.snaps_per_batch])
            loss = Fn.cross_entropy(model(x, s, d, inv), y, weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        yv, pv, _ = predict(model, batcher, va)
        f1 = f1_score(yv, pv, average="macro", labels=[0, 1, 2], zero_division=0)
        hist.append({"epoch": ep, "loss": float(np.mean(losses)), "val_macro_f1": float(f1)})
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in model.state_dict().items()}
        if verbose and (ep % 10 == 0 or ep == int(gc["epochs"]) - 1):
            print(f"  [graphsage] epoch {ep:3d} loss {np.mean(losses):.4f} val macro-F1 {f1:.4f}")
    model.load_state_dict(best_state)
    yt, pt, st = predict(model, batcher, te)
    return model, {"history": hist, "best_val_macro_f1": float(best), "class_weights": w.tolist(),
                   "test": transition_metrics(yt, pt, st),
                   "test_persistence": transition_metrics(yt, st, st)}


@torch.no_grad()
def compute_embeddings(model, batcher: SnapshotBatcher) -> np.ndarray:
    """(n_ep, T, N, 32) second-layer embeddings for every node and time t = 0..T-1 (Sec 4.1.4)."""
    model.eval()
    n_ep, T1, N = batcher.states.shape
    out = np.zeros((n_ep, T1 - 1, N, model.l2.lin.out_features), dtype=np.float32)
    snaps = _snaps(range(n_ep), T1 - 1)
    B = batcher.snaps_per_batch * 4
    for i in range(0, len(snaps), B):
        sn = snaps[i:i + B]
        x, s, d, inv, _, _ = batcher.batch(sn)
        h = model.embed(x, s, d, inv).numpy().reshape(len(sn), N, -1)
        out[sn[:, 0], sn[:, 1]] = h
    return out
