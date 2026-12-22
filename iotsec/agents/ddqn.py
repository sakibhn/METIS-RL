# PARKED - not part of the thesis draft (Ch. 3-4). Kept for later decisions; NOT used by METIS-RL.ipynb or
# iotsec/experiments/thesis_pipeline.py. See docs/SCOPE.md.
"""Shared-parameter Double DQN over items (CLAUDE.md §8, Track A).

One Q-network scores every item (device / boundary edge / partition) -> Q(x_i, a) for 6 actions,
masked by item type and current response. Execution: per item a* = argmax_a Q; score = Q(a*) - Q(keep);
items with positive score are passed to the env with priority = score, and the env takes them greedily
until each gateway's measured budget is spent (so the budget can never be exceeded).
Learning: item-level transitions with the env's decomposed item reward, gamma_RL = 0.9 (sequential,
responses change the epidemic), double-DQN target, Huber loss, dueling head, target-network sync.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from ..env.gym_env import KEEP, N_ACT, OBS_DIM


class QNet(nn.Module):
    def __init__(self, d_in=OBS_DIM, hidden=128, n_act=N_ACT, dueling=True):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.dueling = dueling
        self.adv = nn.Linear(hidden, n_act)
        self.val = nn.Linear(hidden, 1) if dueling else None

    def forward(self, x, mask=None):
        h = self.body(x)
        a = self.adv(h)
        if self.dueling:
            if mask is not None:
                am = (a * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp(min=1)
            else:
                am = a.mean(-1, keepdim=True)
            a = self.val(h) + a - am
        if mask is not None:
            a = a.masked_fill(mask == 0, -1e9)
        return a


class Replay:
    def __init__(self, cap: int, d: int, seed: int = 0):
        self.cap, self.i, self.full = cap, 0, False
        self.o = np.zeros((cap, d), np.float32)
        self.o2 = np.zeros((cap, d), np.float32)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.d = np.zeros(cap, np.float32)
        self.m2 = np.zeros((cap, N_ACT), np.float32)
        self.rng = np.random.default_rng(seed)

    def add(self, o, a, r, o2, d, m2):
        n = len(a)
        idx = (self.i + np.arange(n)) % self.cap
        self.o[idx], self.a[idx], self.r[idx], self.o2[idx], self.d[idx], self.m2[idx] = o, a, r, o2, d, m2
        self.full |= self.i + n >= self.cap
        self.i = (self.i + n) % self.cap

    def __len__(self):
        return self.cap if self.full else self.i

    def sample(self, b):
        j = self.rng.integers(0, len(self), b)
        t = torch.as_tensor
        return t(self.o[j]), t(self.a[j]), t(self.r[j]), t(self.o2[j]), t(self.d[j]), t(self.m2[j])


class DDQNAgent:
    name = "ddqn"

    def __init__(self, cfg: dict, seed: int = 0):
        ac = cfg["agent"]
        torch.manual_seed(seed)
        self.cfg = ac
        self.q = QNet(hidden=int(ac["hidden"]), dueling=bool(ac["dueling"]))
        self.qt = QNet(hidden=int(ac["hidden"]), dueling=bool(ac["dueling"]))
        self.qt.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=float(ac["lr"]))
        self.gamma = float(ac["gamma"])
        self.buf = Replay(int(ac["buffer"]), OBS_DIM, seed)
        self.rng = np.random.default_rng(seed)
        self.eps = 0.0
        self.n_updates = 0
        self.reward_scale = 1.0 / float(cfg["env"]["reward"]["infection"])

    def reset(self, env):
        pass

    @torch.no_grad()
    def act(self, env, obs, info):
        mask = info["mask"]
        q = self.q(torch.as_tensor(obs), torch.as_tensor(mask, dtype=torch.float32)).numpy()
        a = q.argmax(1)
        score = q[np.arange(len(a)), a] - q[:, KEEP]
        a = np.where(score > 0, a, KEEP)
        if self.eps > 0:
            explore = self.rng.random(len(a)) < self.eps
            if explore.any():
                m = mask[explore].astype(float)
                rnd = (self.rng.random(m.shape) * m).argmax(1)
                a[explore] = rnd
                score[explore] = self.rng.random(explore.sum())
        return {"act": a, "prio": score}

    def observe(self, obs, info, executed, item_reward, obs2, info2, done):
        self.buf.add(obs, executed, item_reward * self.reward_scale, obs2,
                     np.full(len(executed), float(done)), info2["mask"].astype(np.float32))

    def update(self) -> float | None:
        B = int(self.cfg["batch"])
        if len(self.buf) < B * 4:
            return None
        o, a, r, o2, d, m2 = self.buf.sample(B)
        with torch.no_grad():
            a2 = self.q(o2, m2).argmax(1, keepdim=True)
            y = r + self.gamma * (1 - d) * self.qt(o2, m2).gather(1, a2).squeeze(1)
        qa = self.q(o).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = Fn.smooth_l1_loss(qa, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        self.n_updates += 1
        if self.n_updates % int(self.cfg["target_sync"]) == 0:
            self.qt.load_state_dict(self.q.state_dict())
        return float(loss.item())

    def save(self, path):
        torch.save(self.q.state_dict(), path)

    def load(self, path):
        self.q.load_state_dict(torch.load(path, map_location="cpu"))
        self.qt.load_state_dict(self.q.state_dict())


def train_ddqn(make_env, cfg: dict, seed: int = 0, verbose: bool = True, log_every: int = 10):
    """make_env(budget_frac) -> env. Budget fraction is sampled per episode from the sweep so one agent
    covers the containment-vs-budget curve (budget is part of its observation)."""
    ac = cfg["agent"]
    agent = DDQNAgent(cfg, seed)
    rng = np.random.default_rng(seed)
    fracs = list(cfg["env"]["budget_frac_sweep"])
    envs = {f: make_env(f) for f in fracs}
    hist = []
    E = int(ac["episodes"])
    for ep in range(E):
        agent.eps = max(float(ac["eps_end"]), float(ac["eps_start"]) - (float(ac["eps_start"]) - float(ac["eps_end"]))
                        * ep / max(1, int(ac["eps_decay_episodes"])))
        f = fracs[int(rng.integers(len(fracs)))]
        env = envs[f]
        obs, info = env.reset(seed=int(rng.integers(2**31)))
        done, losses = False, []
        while not done:
            action = agent.act(env, obs, info)
            obs2, raw, done, _, info2 = env.step(action)
            agent.observe(obs, info, info2["executed"], info2["item_reward"], obs2, info2, done)
            for _ in range(int(ac["updates_per_step"])):
                l = agent.update()
                if l is not None:
                    losses.append(l)
            obs, info = obs2, info2
        m = info2["episode"]
        hist.append({"episode": ep, "budget_frac": f, "eps": agent.eps, "loss": float(np.mean(losses)) if losses else None,
                     **{k: v for k, v in m.items() if k != "action_counts"}})
        if verbose and (ep % log_every == 0 or ep == E - 1):
            print(f"  [ddqn] ep {ep:4d} eps {agent.eps:.2f} B={f:<5} return {m['raw_return']:8.1f} "
                  f"cross {m['cross_infections']:3d} inf {m['infections']:3d} benign% {m['benign_restricted_pct']:.2f}")
    agent.eps = 0.0
    return agent, hist
