# Evidence audit — every component, its source, and its status

Status legend
- **T** = in our thesis draft (Ch. 3–4) · **C** = in CLAUDE.md (team design, beyond the draft) · **X** = added during implementation, in neither
- **Ref** = backed by a citable source · **Assume** = our assumption, no source yet → must be cited, swept (sensitivity), or removed
- References marked *(verify)* must be checked against the original PDF before they go into the thesis.

## 1. Data and graph

| Component | Code | Scope | Source | Status |
|---|---|---|---|---|
| BoT-IoT flows, labels | `data/schema.py` | T | Koroniotis et al., *FGCS* 100 (2019) 779–796 | Ref |
| BoT-IoT class imbalance (477 normal flows in 5%) | `data/ingest.py` warning | X | Peterson et al., *SOSE* 2021 (Bot-IoT review) | Ref |
| Directed flow graph, Eq. 3.1–3.2 | `graph/build.py` | T | thesis Sec 3.2 | Ref (ours) |
| 9 static node features | `graph/build.py` | T | thesis Sec 4.1.1 | Ref (ours) |
| Uniform reservoir sampling of flow pools | `data/ingest.py` | X | Efraimidis & Spirakis, *IPL* 97(5) 2006 (random-key top-n); Vitter, *ACM TOMS* 1985 | Ref |
| Overlay topology when real graph too small | `graph/build.py` | C (idea) / X (details) | Barabási & Albert, *Science* 1999 (topology). **Sampling real edge traffic onto the overlay: no source** | Assume |
| Auto-switch rule (|V|<200, leaf_frac>0.6) | `graph/build.py` | X | none | Assume |

## 2. Partitioning

| Component | Code | Scope | Source | Status |
|---|---|---|---|---|
| Log edge weight Eq. 3.4 | `graph/partition.py` | T | thesis Sec 3.3 | Ref (ours) |
| METIS multilevel k-way | `graph/partition.py` (pymetis) | T | Karypis & Kumar, *SIAM J. Sci. Comput.* 20(1) 1998; *JPDC* 48(1) 1998 | Ref |
| Fallback partitioner (greedy growing + gain-based refinement) | `graph/partition.py` | X | gain = thesis Eq. 3.8; Fiduccia & Mattheyses, DAC 1982 | Ref (method) — only used where pymetis is missing |
| k = round(|V|/60) | `graph/partition.py` | X | none | Assume → report k-sweep instead |
| Random / subnet arms | `graph/partition.py` | C | sensitivity design | Ref (design) |

## 3. Epidemic

| Component | Code | Scope | Source | Status |
|---|---|---|---|---|
| Discrete-time stochastic SIR, seeds, flow-based p | `epidemic/sir.py` | T | thesis Sec 3.4; Kermack & McKendrick 1927; IoT botnet epidemic modelling: Acarali et al., *SCN* 2019 | Ref |
| Per-cluster SIR (cut edges dropped) | `epidemic.mode=cluster_isolated` | T | thesis Sec 3.4 | Ref (ours) — kept as baseline |
| Global SIR over cut edges | `epidemic.mode=global` | C | validity rule 1 | Ref (design) |
| p = 1−exp(−βw), T_c = ⟨k_in⟩/⟨k_in k_out⟩, T_uv | `epidemic/sir.py` | C | Pastor-Satorras et al., *Rev. Mod. Phys.* 87 (2015) 925 *(verify eq. numbers 59, 73)* | Ref (verify) |
| β solved so mean T = t_mult·T_c | `epidemic/sir.py` | C | follows from the above | Ref |
| SIS variant (reboot clears Mirai) | `epidemic.model=SIS` | C | Antonakakis et al., *USENIX Security* 2017 | Ref |
| γ = 0.2, 20 steps | config | T | thesis draft values | Ref (ours) |

## 4. Observation / detection

| Component | Code | Scope | Source | Status |
|---|---|---|---|---|
| State one-hot in GNN input | removed | T → removed | label leakage (validity rule 2) | Removed — must be justified in thesis with the v0 experiment |
| Emission (I → attack flows, S/R → normal flows) | `emission/emitter.py` | C | idea in CLAUDE.md §6 | Ref (design) |
| attack_fraction 0.6, scan_prob 0.3, attack_rate_mult 2, base_rate 4 | config | X | Mirai scans random IPs on 23/2323 (Antonakakis 2017) supports *that* scanning exists, not the numbers | **Assume → sweep or cite** |
| Tier 0 decaying-window stats | `detect/tier0.py` | C | features inspired by Kitsune: Mirsky et al., NDSS 2018 | Ref (features) |
| Tier 0 anomaly score = mean clipped z of EWMA vs warm-up baseline | `detect/tier0.py` | X | EWMA chart: Roberts, *Technometrics* 1959; Welford 1962. **Not Kitsune's KitNET autoencoder** | Ref (method) — either rename "EWMA z-score" or implement KitNET |
| GraphSAGE 2-layer mean aggregator, 32-d | `detect/tier1_graphsage.py` | T | Hamilton et al., NeurIPS 2017 | Ref |
| Class weights ∝ 1/√count, mean 1 | `detect/tier1_graphsage.py` | T | thesis Sec 4.1.3 | Ref (ours) |
| int8 dynamic quantisation | `detect/tier1_graphsage.py` | C | PyTorch dynamic quantisation (tool, not method) | Ref (tool) |
| Tier 2 Random Forest on flows | `detect/tier2.py` | C (idea) / X (choice) | Breiman 2001; RF on BoT-IoT: Koroniotis 2019 baselines | Ref |
| Device verdict if ≥30% flows flagged | `env/gym_env.py` | X | none | **Assume → sweep** |
| Boundary z_uv features + 3-class labels | `detect/boundary.py` | C | CLAUDE.md §7 | Ref (design) |
| Exposure recall metric | `detect/boundary.py` | X | follows from label definition (transmission is decided after observation) | Ref (argument) |

## 5. Decision layer

| Component | Code | Scope | Source | Status |
|---|---|---|---|---|
| Problem: control partially observed epidemic on a graph with limited interventions, sequential, RL+GNN | `env/`, `agents/` | C | **Meirom et al., ICML 2021 (RLGN)** — closest prior work | Ref — must be cited as the base formulation |
| One-step bandit, γ=0, ±1 reward | — | T | thesis Sec 4.1.5 | Replaced (validity rule 3) |
| Isolate on positive inspection | baselines | C | Meirom 2021 (test → quarantine) | Ref |
| Rate-limit response | `env/simulator.py` | C | Williamson, ACSAC 2002 ("virus throttling") | Ref (concept); **ρ=0.3 is Assume** |
| Restrict-to-normal (allow-list learned in warm-up) | `env/simulator.py` | C | RFC 8520 MUD (Lear et al. 2019) allow-listing for IoT | Ref (concept) |
| Block inter-partition edges | `env/`, baselines | C | Zhang, Sadler & Blum, *IEEE TSIPN* 2021 (inter-cluster transmission control); Matamalas et al., *Sci. Adv.* 2018 (link deactivation) | Ref |
| Budget per gateway in measured CPU-ms, greedy by score | `env/gym_env.py` | C | ranking-then-select-top under budget: Meirom 2021 Sec 4.3 | Ref (selection) |
| Budget = Tier0 + frac × full cost | `env/gym_env.py` | X | none | Assume (ms mode is the defensible one) |
| Shared Q-net over items, per-item Q | `agents/ddqn.py` | C | DDQN: van Hasselt et al., AAAI 2016; dueling: Wang et al., ICML 2016; item-wise Q decomposition: Ie et al. (SlateQ), IJCAI 2019 | Ref |
| Per-item reward attribution rule | `env/gym_env.py` | X | value decomposition idea: Sunehag et al. (VDN), AAMAS 2018. **Our attribution rule itself: no source** | **Assume → justify or replace with global reward** |
| Reward weights λ1..λ4 | config | C | team's earlier design, no literature | Assume → sweep (collateral sweep exists) |

## 6. Evaluation

| Component | Code | Scope | Source | Status |
|---|---|---|---|---|
| IQM + stratified bootstrap CIs | `experiments/stats.py` | C | Agarwal et al., NeurIPS 2021 (rliable) | Ref |
| Plots use mean (zero-inflated outbreaks) | `experiments/report.py` | X | deviation from rule 7, argued from data | Assume → discuss with team |
| Containment probability metric | not yet | — | Meirom 2021 "%contained" | Ref — **should add** |
| Common random numbers across policies | `experiments/evaluate.py` | X | standard variance reduction (Law & Kelton, *Simulation Modeling and Analysis*) | Ref |

## 7. Explainability (not implemented yet — candidates, all citable)

| Target | Method | Source |
|---|---|---|
| Tier 2 RF verdicts | TreeSHAP | Lundberg et al., *Nature Mach. Intell.* 2020 |
| Tier 1 GraphSAGE beliefs | GNNExplainer (which neighbours/features drove b_v) | Ying et al., NeurIPS 2019 |
| Boundary risk MLP | Integrated Gradients or KernelSHAP | Sundararajan et al., ICML 2017; Lundberg & Lee, NeurIPS 2017 |
| DDQN decisions | SHAP on advantage Q(a*)−Q(keep) per item + per-decision log (budget left, cost, belief, why chosen over next item) | Lundberg & Lee 2017; survey: Puiutta & Veith, CD-MAKE 2020 |
| Prior work combining GNN IDS + SHAP | — | Luša et al., *Modelling* 2025 (TE-G-SAGE); Mwiga et al. 2026 (GCN-DQN + LIME/SHAP) |
