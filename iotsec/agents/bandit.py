"""Local node classifier — thesis Sec 4.1.4-4.1.6 (implemented as written).

Target (Sec 4.1.4): y_{v,t+1} = 1 (Bot) if s_{v,t+1} = I, else 0 (Non-bot); input = frozen GraphSAGE
embedding of v at time t.
Agent (Sec 4.1.5): one-step contextual bandit. A DQN-like network has two outputs = estimated one-step
reward of the actions Non-bot / Bot. Reward +1 for a correct classification, -1 otherwise. The action does
not affect the SIR process, so the discount rate is 0: the target for the chosen action is just r.
Evaluation (Sec 4.1.6): same train/val/test episode split as GraphSAGE; validation for model selection;
per-cluster class proportions, precision, recall, macro-F1; compared with a supervised classifier on the
same embeddings and with the 'persistent' baseline (Bot at t+1 iff infected at t).

Hyper-parameters below (hidden size, epsilon schedule, epochs, batch, lr, the choice of logistic
regression as the supervised classifier) are NOT specified in the draft — they are our choices and are
listed as assumptions in docs/EVIDENCE.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score


class BanditQNet(nn.Module):
    def __init__(self, d_in=32, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def forward(self, x):
        return self.net(x)          # [Q(Non-bot), Q(Bot)] = expected one-step reward


def train_bandit(X, y, Xv, yv, cfg: dict, seed: int, verbose=True):
    bc = cfg["bandit"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    q = BanditQNet(X.shape[1], int(bc["hidden"]))
    opt = torch.optim.Adam(q.parameters(), lr=float(bc["lr"]))
    Xt, yt = torch.as_tensor(X), torch.as_tensor(y.astype(np.int64))
    E, B = int(bc["epochs"]), int(bc["batch"])
    best, best_state, hist = -1.0, None, []
    for ep in range(E):
        eps = max(float(bc["eps_end"]), float(bc["eps_start"]) * (1 - ep / max(1, E - 1)))
        q.train()
        perm = torch.as_tensor(rng.permutation(len(X)))
        rewards = []
        for i in range(0, len(perm), B):
            j = perm[i:i + B]
            with torch.no_grad():
                greedy = q(Xt[j]).argmax(1)
            explore = torch.as_tensor(rng.random(len(j)) < eps)
            a = torch.where(explore, torch.as_tensor(rng.integers(0, 2, len(j))), greedy)
            r = torch.where(a == yt[j], 1.0, -1.0)                      # +1 correct, -1 wrong
            pred_r = q(Xt[j]).gather(1, a.unsqueeze(1)).squeeze(1)
            loss = Fn.mse_loss(pred_r, r)                                # gamma = 0: target is r
            opt.zero_grad()
            loss.backward()
            opt.step()
            rewards.append(r.mean().item())
        pv = predict_bandit(q, Xv)
        f1 = f1_score(yv, pv, average="macro", labels=[0, 1], zero_division=0)
        hist.append({"epoch": ep, "eps": eps, "mean_reward": float(np.mean(rewards)), "val_macro_f1": float(f1)})
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in q.state_dict().items()}
        if verbose and (ep % 5 == 0 or ep == E - 1):
            print(f"  [bandit] epoch {ep:3d} eps {eps:.2f} mean reward {np.mean(rewards):+.3f} val macro-F1 {f1:.4f}")
    q.load_state_dict(best_state)
    return q, hist


@torch.no_grad()
def predict_bandit(q, X):
    q.eval()
    return q(torch.as_tensor(X)).argmax(1).numpy()


def train_supervised(X, y, seed: int):
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    return clf.fit(X, y)


def per_cluster_report(y, pred, cluster, name: str) -> pd.DataFrame:
    rows = []
    for c in [*np.unique(cluster), "all"]:
        m = np.ones(len(y), bool) if c == "all" else cluster == c
        yy, pp = y[m], pred[m]
        rows.append({"model": name, "cluster": c, "n": int(m.sum()), "bot_share": float(yy.mean()),
                     "precision_bot": float(precision_score(yy, pp, zero_division=0)),
                     "recall_bot": float(recall_score(yy, pp, zero_division=0)),
                     "macro_f1": float(f1_score(yy, pp, average="macro", labels=[0, 1], zero_division=0))})
    return pd.DataFrame(rows)


def flatten(emb, states, part, episodes):
    """emb (n_ep, T, N, d), states (n_ep, T+1, N) -> X, y(t+1 is I), s_t, cluster, for given episodes."""
    e = np.asarray(episodes)
    X = emb[e].reshape(-1, emb.shape[-1])
    y = (states[e, 1:] == 1).reshape(-1).astype(np.int64)
    s_now = states[e, :-1].reshape(-1)
    cl = np.broadcast_to(part, states[e, :-1].shape).reshape(-1)
    return X, y, s_now, cl
