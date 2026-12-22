# CLAUDE.md — IoT Botnet Containment Thesis (implementation context)

Thesis: **"Enhancing IoT Security using Reinforcement Learning"**. Undergraduate CSE team, University of Dhaka.
The thesis is written in LaTeX (separate repo/folder). This file only covers **the code**.

> **CURRENT SCOPE (decided 2026-12-22):** only the thesis draft Chapter 3–4 is active, implemented as written
> (`METIS-RL.ipynb` → `iotsec/experiments/thesis_pipeline.py`, `configs/thesis.yaml`). Everything below
> (gateways, budgets, Tier 0/1/2, global SIR with responses, DDQN, validity rules 1–3) describes the
> **parked** extended design (files marked `# PARKED`). Do not re-enable parked parts or add features beyond
> the draft without the team's decision; every component needs a reference (docs/EVIDENCE.md). See docs/SCOPE.md.

---

## 1. What we are building (one paragraph)

A partitioned IoT network where each partition is managed by one gateway that has a **fixed, measured CPU budget**.
A cheap always-on detector (Tier 0) watches every device. An **RL agent** decides where to spend the remaining
budget (run the partition GNN, deep-inspect one device, ask the neighbouring gateway about a boundary edge)
and how to **respond proportionally** (restrict-to-normal, rate-limit, isolate). Botnet spread is simulated with
**one global SIR on the full host graph**, including cut edges, so infection really crosses partitions.
Goal: contain cross-partition spread at the lowest compute cost and the lowest collateral damage.

Research question: *On gateways with a fixed, measured compute budget, which devices and cross-partition links
should be analysed deeply, and which proportional responses applied, so botnet spread is contained at the lowest cost?*

---

## 2. Hard constraints

- **Compute:** Google Colab + our own local PCs. No HPC. Code must run on CPU. Keep memory small; stream/chunk data.
- **Inference target:** a Raspberry Pi 4/5-class gateway. If no Pi, profile inside a container capped with
  `docker run --cpus=1 --memory=2g` and say so in results.
- **Rule:** train anywhere; run where we claim it runs; measure it there.
- **Never run real malware.** A propagation emulator, if built, is a toy self-written spreader in an isolated
  Docker network/VLAN with no Internet route.
- We **adopt** models from papers; we do not invent new math (see §5 for sources).

---

## 3. Validity rules (do NOT break these; a reviewer will catch them)

1. **One global epidemic.** SIR runs on the complete directed graph *with* cut edges. Partitions only *observe* their part.
   The old per-cluster SIR (cut edges dropped) is kept only as the "cluster-isolated" baseline.
2. **No label leakage.** The GNN input must NOT contain the node's true SIR state (the old `onehot(s_{v,t})` is removed).
   Nodes emit observable traffic that depends on hidden state (§6). The model must infer infection from behaviour.
3. **Actions change the epidemic.** Responses modify transmission probabilities → problem is sequential, discount γ_RL > 0.
   A one-step bandit with γ = 0 is not acceptable.
4. **Budget is a hard constraint** enforced by **action masking**; the agent can never exceed it.
5. **Costs are measured**, in CPU-milliseconds per stage, not symbolic constants.
6. **No future leakage** in features (only current window + labels already returned by inspection).
7. **Evaluation:** ≥10 seeds, IQM + bootstrap CIs (`rliable`), temporal splits, test on unseen botnet families.
8. Always report the unshaped / raw metric even if reward shaping is used.

---

## 4. Pipeline

```
Flow logs (BoT-IoT / CICIoT2023 / IoT-23)
  → [Sec 3.2] directed, flow-weighted host graph (nodes = IPs, edges = flows; log-scaled weights)
  → [Sec 3.3] weighted METIS partition, k partitions = k gateways; keep boundary-edge table E_B
  → [Sec 3.4] global discrete-time stochastic SIR on the FULL graph (hidden ground truth)
  → emission: infected nodes emit attack flows, S/R nodes emit normal flows
  → Tier 0: per-device streaming stats + small anomaly score (always on)
  → Tier 1: partition GraphSAGE (no state one-hot), int8 at inference → belief b_v, embedding h_v
  → Boundary exchange: (h, b) of boundary endpoints only (~132 bytes/node)
  → RL allocator/responder (budget-masked) → actions
  → actions modify the global SIR transmission probabilities → next step
```

### Tiers

| Tier | What | When | Cost target (measure it) |
|---|---|---|---|
| 0 | Per-device "pattern of life": decaying-window stats (packet rate, fan-out, distinct ports, new vs seen destinations, periodicity) + small online anomaly score (Kitsune-style) | Always, every device | µs/packet, few KB/device |
| 1 | Partition GraphSAGE → belief + embedding per device | When agent asks | ms/window, grows with partition size |
| 2 | Deep inspection of one device (heavier model / Zeek / Suricata); reveals true state next step | Rationed | 10s–100s ms per device-window |
| Boundary | Exchange (embedding, belief) with neighbouring gateway | When a boundary edge is active | ~132 B/node |

### Actions
- **Spend:** Tier 1 on partition · Tier 2 on device d · request neighbour view of boundary edge
- **Respond:** restrict-to-normal (allow only destinations/ports seen in the learned normal period) · rate-limit · isolate
- **Wait**

Effect on SIR for edge (u,v): `p'_{u→v,t} = p_{u→v} · m(a)` with
`m(allow)=m(monitor)=1`, `m(rate_limit)=ρ` (start ρ=0.3), `m(block/isolate)=0`.
Restrict-to-normal: set m=0 for edges to destinations/ports not in the device's normal profile.

---

## 5. Epidemic model (Sec 3.4) — adopted, cite don't derive

Discrete-time stochastic SIR on the directed flow-weighted graph.

- Per-edge, per-step infection probability: `p_uv = 1 − exp(−β · w_uv)`
  (Pastor-Satorras et al., Rev. Mod. Phys. 87, 2015, Eq. 59; weighted nets Sec VII.B.3)
- Recovery probability γ per step; mean infectious period 1/γ.
- Directed epidemic threshold: `T_c = ⟨k_in⟩ / ⟨k_in · k_out⟩` (same paper, Eq. 73)
- Per-edge transmissibility over an infectious period: `T_uv = p_uv / (1 − (1 − p_uv)(1 − γ))`
- **Choosing β, γ (no fitting):** compute T_c from our graph; pick β so mean T is above T_c.
  Sweep mean T ∈ {1.5, 2, 3} × T_c and γ ∈ {0.1, 0.2, 0.3}.
- Old draft values: β = 0.35, γ = 0.20 (symbols were lost in the LaTeX; verify).
- Episodes: 20 steps. Seed strategies: the three from Sec 3.4.1.
- The simulator must **record the source** of each infection (needed for edge labels, §7).
- Optional: SIS sensitivity check (Mirai lives in RAM; reboot cleans but stays vulnerable). Optional SEIR upgrade.
- Related same-stack paper: Meirom et al., ICML 2021 (GNN + RL controlling partially observed SEIR on a graph).

---

## 6. Emission model (fixes leakage)

At each step, for each node: if hidden state = I → sample its outgoing flow features from BoT-IoT **attack** flows;
if S or R → sample from **normal** flows. Keep per-node volume scaling. Labels seed the epidemic; propagation is simulated
(BoT-IoT has no device-to-device spread — state this explicitly).

---

## 7. Cross-edge (boundary) features and labels (Sec 3.6)

`E_B = {(u,v) ∈ E : P(u) ≠ P(v)}`. For boundary edge (u∈A, v∈B) at step t:

`z_uv,t = [ h_u^A ‖ b_u^A ‖ h_v^B ‖ b_v^B ‖ e_uv,t ‖ q_uv,t ]`

- `h` = 32-d GraphSAGE embedding, `b` = infection belief (each side computes its own endpoint)
- `e_uv,t` = edge traffic: log flows/packets/bytes, protocol + top-port histogram, share to scan/telnet ports,
  mean packet size, flow-rate z-score vs the edge's own history
- `q_uv,t` = structure: u's out-degree to other partitions, #distinct partitions u contacts, in-degree of v,
  rank of edge among A's cut edges

3-class label from ground truth:
- **propagation**: s_u=I, s_v=S, and v infected via u at t+1
- **suspicious**: s_u=I, s_v=S, no transmission
- **normal**: otherwise

Small MLP on z → 3 classes (class-weighted; propagation is rare) = cross-edge risk score `r_uv,t`.

---

## 8. RL agent

- **One shared Q-network** (parameter sharing) scores every device and boundary edge; one policy per gateway at execution.
- **Selection:** take actions greedily by score until the budget is spent → budget can never be exceeded (masking).
- **State per item** includes what greedy top-K lacks: Tier-0 score, GNN belief/embedding, boundary messages,
  spread history, previous action, steps since last action, **remaining budget**, partition context (pooled summary).
- **Algorithm (Track A):** DDQN (dueling optional), γ_RL = 0.9, 20-step episodes.
- **Reward:** − infections (weighted higher for cross-partition) − collateral (benign traffic restricted) − cost terms − small
  penalty for changing action (anti-flapping). Starting weights from earlier design: λ1=10 (infection), λ2=1 (benign blocked),
  λ3=0.2 (inspection), λ4=0.05 (action change). Track A: sweep the collateral weight and plot the trade-off.
  Track B: Lagrangian constraint (benign restricted ≤ target, e.g. 1%).
- Environment: **Gymnasium** env with per-window budget in measured CPU-ms.

---

## 9. Partitioning notes (METIS)

- Weighted METIS on log-scaled edge weights, minimise weighted edge-cut → cut edges are the low-traffic links.
- **Before anything else** print |V|, |E|, degree distribution, and #boundary edges for k = 2…16.
  If the graph is a few hubs + many leaves, large k gives trivial partitions and almost no cut edges.
  Fallbacks: overlay traffic on a larger topology (Barabási–Albert or real IoT topology), or add CTU-13 / IoT-23 / TON_IoT hosts.
- For ~100-node graphs the multilevel coarsening barely runs (CoarsenTo = max(n/(40·max(log2 k,1)), 30k));
  describe it as recursive bisection + FM refinement on the near-original graph.
- Partition sensitivity experiment: **METIS vs random vs subnet (/24)**.
- Earlier prototype used subnet (/24 prefix) as partition unit; current thesis uses METIS. Subnet is now a comparison arm.

---

## 10. Datasets

| Dataset | Use |
|---|---|
| BoT-IoT | Current main source for graph + attack/normal flow pools |
| CICIoT2023 | Second flow pool; 105 real IoT devices, flat topology |
| IoT-23 | **Unseen-family tests**: train on Mirai-type, test on Gafgyt, Torii, Hajime, Okiru |
| CTU-13 | Real subnets; more hosts if graph is too small |
| N-BaIoT | **Ruled out** — no src/dst addresses, no graph |

---

## 11. Baselines and metrics

Baselines (build these BEFORE the RL agent so we have results either way):
no response · full inspection (no budget, upper bound) · top-K by Tier-0 score · Darktrace-style rule
(Tier-0 anomaly + threshold + restrict-to-normal) · partition-local only (Qian-style, no boundary handling) ·
source-only rule (block if b_u > τ) · fixed fusion (noisy-OR / Dempster–Shafer of b_u, b_v) + threshold ·
risk MLP + threshold (no RL) · centralised full-graph GraphSAGE (upper bound) · oracle with true states ·
block all boundary edges. Track B: Whittle-index / NeurWIN-style.

Metrics: cross-partition infections per episode · #partitions reached · time to first cross-partition infection ·
final infected fraction · time-to-contain · benign traffic restricted (%) · edge macro-F1 + propagation recall ·
bytes exchanged per step · **containment vs budget curve** · hardware table (max packet rate with no drops, decision
latency, peak RAM, power) per tier and end to end.

---

## 12. Plan (Track A — thesis due end of January 2027)

| Week | Dates | Deliverable |
|---|---|---|
| 1 | 15–21 Dec | Global SIR with cut edges; drop state one-hot; cost profiling of each stage on Pi / capped container |
| 2 | 22–28 Dec | Emission model; Tier 0 per-device baseline; Gymnasium env with CPU-ms budget |
| 3 | 29 Dec–4 Jan | Baselines: no response, top-K, Darktrace-style rule, partition-local |
| 4 | 5–11 Jan | RL allocator (shared Q-net, greedy-by-score under budget); actions: Tier 1, Tier 2, restrict, isolate, wait |
| 5 | 12–18 Jan | 10 seeds; containment vs budget; collateral; partition sensitivity; Pi hardware table |
| 6 | 19–25 Jan | Results + implementation chapters |
| 7 | 26–31 Jan | Code clean-up + README |

Left out of Track A (future work): two-Pi closed loop with nftables, propagation emulator, Lagrangian constraint,
Whittle baseline, CTDE multi-agent training.

**Parked (do not implement unless asked):** fuzzy belief encoders, spiking nets, full CTDE/QMIX MARL, blockchain trust,
LLM agents, teacher–student distillation, trust-edge GAT pipeline from the earlier design.

---

## 13. Code conventions

- Python 3, PyTorch, PyTorch Geometric, Gymnasium, scikit-learn, NetworkX, `pymetis` (or METIS via PyG `ClusterData`).
- Everything driven by config files (YAML); every run takes a `--seed`; results reproducible from config.
- Code lives in the `iotsec/` package (subpackages: data, graph, epidemic, emission, detect, env, agents,
  profiling, experiments). `METIS-RL.ipynb` is a thin driver; `scripts/run.py` is the CLI.
- Input data stays CSV for now (chunked); loaders accept parquet too. Intermediate artifacts are cached as parquet/npz.
- Nothing may assume the 5% subset: number of files, nodes, k and partitions are all derived from data/config.
- Profile the **whole pipeline** (feature extraction + graph build often cost more than the model).
- Keep GNN small: 32-d embeddings, sampled neighbours, int8 quantisation for inference timing.
- Don't hardcode cost constants: load them from a measured `cost_profile.json`.

---

## 14. Known issues in the LaTeX draft (for consistency with code)

- Table 2.1 lists N-BaIoT as our dataset → should be BoT-IoT.
- Sec 3.5.5 describes a γ=0 contextual bandit → replace with the sequential formulation above.
- Sec 1.2 promises overhead/scalability results → code must produce compute, memory and bytes-exchanged numbers.
