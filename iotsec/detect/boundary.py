# PARKED - not part of the thesis draft (Ch. 3-4). Kept for later decisions; NOT used by METIS-RL.ipynb or
# iotsec/experiments/thesis_pipeline.py. See docs/SCOPE.md.
"""Cross-partition (boundary) edge analysis (CLAUDE.md §7, thesis Sec 4.2).

z_uv,t = [h_u | b_u | h_v | b_v | e_uv,t | q_uv]      (32+1+32+1+8+4 = 78 dims)
Each gateway computes h, b for its own endpoint; the neighbour's (h_v, b_v) arrive in a 132-byte message.
3-class label: 0 normal, 1 suspicious (s_u=I, s_v=S, no transmission), 2 propagation (v infected via u at t+1).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from ..graph.build import HostGraph
from ..graph.partition import Partition
from .tier1_graphsage import class_weights

N_Q = 4
CLASSES = ["normal", "suspicious", "propagation"]


def structural_features(g: HostGraph, P: Partition, beids: np.ndarray) -> np.ndarray:
    """q_uv: u's out-degree to other partitions, #distinct partitions u contacts, in-degree of v,
    rank of edge among A's cut edges (by flows, 0 = largest, normalised). log1p on counts."""
    cut = P.part[g.src] != P.part[g.dst]
    cut_out = np.bincount(g.src[cut], minlength=g.n)
    pairs = np.unique(np.stack([g.src[cut], P.part[g.dst[cut]]], 1), axis=0) if cut.any() else np.zeros((0, 2), int)
    n_parts = np.bincount(pairs[:, 0], minlength=g.n) if len(pairs) else np.zeros(g.n)
    in_deg = np.bincount(g.dst, minlength=g.n)
    pa = P.part[g.src[beids]]
    rank = np.zeros(len(beids))
    for p in np.unique(pa):
        idx = np.flatnonzero(pa == p)
        order = np.argsort(-g.flows[beids[idx]], kind="stable")
        r = np.empty(len(idx))
        r[order] = np.arange(len(idx))
        rank[idx] = r / max(len(idx) - 1, 1)
    u, v = g.src[beids], g.dst[beids]
    return np.column_stack([np.log1p(cut_out[u]), np.log1p(n_parts[u]), np.log1p(in_deg[v]), rank]).astype(np.float32)


def edge_z(h: np.ndarray, b: np.ndarray, src: np.ndarray, dst: np.ndarray, e_feat: np.ndarray,
           q: np.ndarray, h_v: np.ndarray | None = None, b_v: np.ndarray | None = None) -> np.ndarray:
    hv = h[dst] if h_v is None else h_v
    bv = b[dst] if b_v is None else b_v
    return np.column_stack([h[src], b[src], hv, bv, e_feat, q]).astype(np.float32)


def edge_labels(prev_state: np.ndarray, src: np.ndarray, dst: np.ndarray, beids: np.ndarray,
                inf_eid: np.ndarray) -> np.ndarray:
    exposed = (prev_state[src] == 1) & (prev_state[dst] == 0)
    y = np.where(exposed, 1, 0)
    y[np.isin(beids, inf_eid)] = 2
    return y.astype(np.int64)


class RiskMLP(nn.Module):
    def __init__(self, d_in: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 3))
        self.register_buffer("x_mean", torch.zeros(d_in))
        self.register_buffer("x_std", torch.ones(d_in))

    def forward(self, z):
        return self.net((z - self.x_mean) / self.x_std)

    @torch.no_grad()
    def proba(self, z: np.ndarray) -> np.ndarray:
        if len(z) == 0:
            return np.zeros((0, 3), np.float32)
        return torch.softmax(self(torch.as_tensor(z, dtype=torch.float32)), -1).numpy()


def train_risk_mlp(Z: np.ndarray, Y: np.ndarray, split: np.ndarray, cfg: dict, seed: int = 0, verbose=True):
    from sklearn.metrics import f1_score
    bc = cfg["boundary"]
    torch.manual_seed(seed)
    model = RiskMLP(Z.shape[1], int(bc["hidden"]))
    tr = split == 0
    model.x_mean.copy_(torch.as_tensor(Z[tr].mean(0)))
    model.x_std.copy_(torch.as_tensor(Z[tr].std(0) + 1e-6))
    w = torch.as_tensor(class_weights(Y[tr], 3), dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=float(bc["lr"]))
    Zt, Yt = torch.as_tensor(Z), torch.as_tensor(Y)
    rng = np.random.default_rng(seed)
    idx_tr = np.flatnonzero(tr)
    best, best_state = -1, None
    for ep in range(int(bc["epochs"])):
        model.train()
        perm = rng.permutation(idx_tr)
        for i in range(0, len(perm), 1024):
            j = torch.as_tensor(perm[i:i + 1024])
            loss = Fn.cross_entropy(model(Zt[j]), Yt[j], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        va = split == 1
        pred = model.proba(Z[va]).argmax(1)
        f1 = f1_score(Y[va], pred, average="macro", labels=[0, 1, 2], zero_division=0)
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in model.state_dict().items()}
        if verbose and (ep % 10 == 0 or ep == int(bc["epochs"]) - 1):
            print(f"  [risk-mlp] epoch {ep:3d} loss {loss.item():.4f} val macro-F1 {f1:.4f}")
    model.load_state_dict(best_state)
    model.eval()
    te = split == 2
    return model, {"best_val_macro_f1": best, "test": edge_metrics(Y[te], model.proba(Z[te]))}


def edge_metrics(y: np.ndarray, proba: np.ndarray) -> dict:
    from sklearn.metrics import confusion_matrix, f1_score, recall_score
    pred = proba.argmax(1)
    rec = recall_score(y, pred, average=None, labels=[0, 1, 2], zero_division=0)
    exp_true, exp_pred = y > 0, pred > 0
    return {"macro_f1": float(f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0)),
            "propagation_recall": float(rec[2]), "suspicious_recall": float(rec[1]),
            # whether an exposed edge transmits is decided by a coin flip AFTER the observation, so
            # propagation vs suspicious is not separable in principle; exposure (1 or 2 vs 0) is.
            "exposure_recall": float((exp_pred & exp_true).sum() / max(exp_true.sum(), 1)),
            "exposure_precision": float((exp_pred & exp_true).sum() / max(exp_pred.sum(), 1)),
            "class_counts": np.bincount(y, minlength=3).tolist(),
            "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()}
