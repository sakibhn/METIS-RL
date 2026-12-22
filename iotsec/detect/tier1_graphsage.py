# PARKED - not part of the thesis draft (Ch. 3-4). Kept for later decisions; NOT used by METIS-RL.ipynb or
# iotsec/experiments/thesis_pipeline.py. See docs/SCOPE.md.
"""Tier 1: partition GraphSAGE (Sec 3.5 / 4.1.2) -> infection belief b_v and 32-d embedding h_v.

Mean aggregation over *incoming* intra-partition neighbours, exactly the thesis layer
    m_v = sum_{u in N_in(v)} h_u / max(1, |N_in(v)|),   h_v' = ReLU(W [h_v || m_v] + b)
Implemented with plain nn.Linear + index_add (no PyG kernels) so it runs on a Pi and int8 dynamic
quantisation applies. Input = 9 static features + 13 Tier-0 features. The true SIR state is NOT an
input (validity rule 2); the target is the current hidden state (I vs not I), inferred from behaviour.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn


class SAGELayer(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.lin = nn.Linear(2 * d_in, d_out)

    def forward(self, x, src, dst, inv_deg):
        m = torch.zeros_like(x).index_add_(0, dst, x[src]) * inv_deg
        return Fn.relu(self.lin(torch.cat([x, m], 1)))


class GraphSAGE(nn.Module):
    def __init__(self, d_in: int, hidden: int = 32):
        super().__init__()
        self.l1 = SAGELayer(d_in, hidden)
        self.l2 = SAGELayer(hidden, hidden)
        self.head = nn.Linear(hidden, 1)
        self.register_buffer("x_mean", torch.zeros(d_in))
        self.register_buffer("x_std", torch.ones(d_in))

    def forward(self, x, src, dst, inv_deg):
        x = (x - self.x_mean) / self.x_std
        h = self.l2(self.l1(x, src, dst, inv_deg), src, dst, inv_deg)
        return self.head(h).squeeze(-1), h


def graph_tensors(n: int, src: np.ndarray, dst: np.ndarray):
    s = torch.as_tensor(src, dtype=torch.long)
    d = torch.as_tensor(dst, dtype=torch.long)
    deg = torch.bincount(d, minlength=n).float().clamp(min=1)
    return s, d, (1.0 / deg).unsqueeze(1)


class Tier1:
    """Wraps a trained GraphSAGE for one view of the graph (partition-local or centralised)."""

    def __init__(self, model: GraphSAGE, n: int, src: np.ndarray, dst: np.ndarray, quantize: bool = False):
        model = model.eval()
        if quantize:
            import warnings
            warnings.filterwarnings("ignore", message=".*quantize.*deprecated.*")
            warnings.filterwarnings("ignore", category=DeprecationWarning, module="torch.ao")
            model = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
        self.model, self.n = model, n
        self.src_np, self.dst_np = src, dst
        self.s, self.d, self.inv = graph_tensors(n, src, dst)

    @torch.no_grad()
    def infer(self, x: np.ndarray, nodes: np.ndarray | None = None):
        """Full forward on this view; returns (belief (N,), emb (N,32)) or only for `nodes`."""
        logit, h = self.model(torch.as_tensor(x, dtype=torch.float32), self.s, self.d, self.inv)
        b = torch.sigmoid(logit).numpy()
        h = h.numpy()
        if nodes is not None:
            return b[nodes], h[nodes]
        return b, h

    def subgraph(self, nodes: np.ndarray) -> "Tier1":
        """View restricted to `nodes` (one partition) — used for per-partition cost profiling."""
        mask = np.zeros(self.n, bool)
        mask[nodes] = True
        keep = mask[self.src_np] & mask[self.dst_np]
        remap = -np.ones(self.n, np.int64)
        remap[nodes] = np.arange(len(nodes))
        t = Tier1.__new__(Tier1)
        t.model, t.n = self.model, len(nodes)
        t.src_np, t.dst_np = remap[self.src_np[keep]], remap[self.dst_np[keep]]
        t.s, t.d, t.inv = graph_tensors(t.n, t.src_np, t.dst_np)
        return t


def class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    """Inverse sqrt frequency, scaled to mean 1 (Sec 4.1.3)."""
    cnt = np.bincount(y, minlength=n_classes).astype(float)
    w = 1.0 / np.sqrt(np.maximum(cnt, 1))
    return w / w.mean()


def train_graphsage(X: np.ndarray, Y: np.ndarray, split: np.ndarray, n: int, src: np.ndarray, dst: np.ndarray,
                    cfg: dict, seed: int = 0, verbose: bool = True):
    """X: (S, N, d) samples (episode-steps), Y: (S, N) 0/1, split: (S,) 0 train / 1 val / 2 test."""
    from sklearn.metrics import f1_score
    tc = cfg["tier1"]
    torch.manual_seed(seed)
    d_in = X.shape[2]
    model = GraphSAGE(d_in, int(tc["hidden"]))
    tr = split == 0
    flat = X[tr].reshape(-1, d_in)
    model.x_mean.copy_(torch.as_tensor(flat.mean(0), dtype=torch.float32))
    model.x_std.copy_(torch.as_tensor(flat.std(0) + 1e-6, dtype=torch.float32))
    w = class_weights(Y[tr].reshape(-1).astype(int), 2)
    opt = torch.optim.Adam(model.parameters(), lr=float(tc["lr"]))
    B = int(tc["batch_graphs"])
    # batched graph = B disjoint copies
    E = len(src)
    s_b = torch.as_tensor(np.concatenate([src + i * n for i in range(B)]), dtype=torch.long)
    d_b = torch.as_tensor(np.concatenate([dst + i * n for i in range(B)]), dtype=torch.long)
    inv_b = (1.0 / torch.bincount(d_b, minlength=B * n).float().clamp(min=1)).unsqueeze(1)

    def run(idx, train):
        bs = len(idx)
        s, d, inv = (s_b[: bs * E], d_b[: bs * E], inv_b[: bs * n])
        x = torch.as_tensor(X[idx].reshape(-1, d_in), dtype=torch.float32)
        y = torch.as_tensor(Y[idx].reshape(-1), dtype=torch.float32)
        logit, _ = model(x, s, d, inv)
        wt = torch.where(y > 0, float(w[1]), float(w[0]))
        loss = Fn.binary_cross_entropy_with_logits(logit, y, weight=wt)
        if train:
            opt.zero_grad()
            loss.backward()
            opt.step()
        return logit.detach().numpy(), loss.item()

    def evaluate(mask):
        idx = np.flatnonzero(mask)
        ps = [run(idx[i:i + B], False)[0] for i in range(0, len(idx), B)]
        p = 1 / (1 + np.exp(-np.concatenate(ps)))
        return p, Y[idx].reshape(-1)

    rng = np.random.default_rng(seed)
    best, best_state, hist = -1, None, []
    tr_idx = np.flatnonzero(tr)
    for ep in range(int(tc["epochs"])):
        model.train()
        perm = rng.permutation(tr_idx)
        losses = [run(perm[i:i + B], True)[1] for i in range(0, len(perm), B)]
        model.eval()
        with torch.no_grad():
            p, y = evaluate(split == 1)
        f1 = f1_score(y, p > 0.5, average="macro", zero_division=0)
        hist.append({"epoch": ep, "loss": float(np.mean(losses)), "val_macro_f1": f1})
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in model.state_dict().items()}
        if verbose and (ep % 10 == 0 or ep == int(tc["epochs"]) - 1):
            print(f"  [tier1] epoch {ep:3d} loss {np.mean(losses):.4f} val macro-F1 {f1:.4f}")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p, y = evaluate(split == 2)
    return model, {"history": hist, "best_val_macro_f1": best, "test": binary_metrics(y, p)}


def binary_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    yh = p > thr
    out = {"accuracy": accuracy_score(y, yh), "balanced_accuracy": balanced_accuracy_score(y, yh),
           "macro_f1": f1_score(y, yh, average="macro", zero_division=0),
           "precision_I": precision_score(y, yh, zero_division=0), "recall_I": recall_score(y, yh, zero_division=0),
           "positive_rate": float(np.mean(y))}
    try:
        out["auc"] = roc_auc_score(y, p)
    except ValueError:
        out["auc"] = float("nan")
    return {k: float(v) for k, v in out.items()}
