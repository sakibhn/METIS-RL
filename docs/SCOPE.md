# Scope: what runs now vs. what is parked

**Active = the thesis draft, Chapter 3–4, implemented as written** (`METIS-RL.ipynb` → `iotsec/experiments/thesis_pipeline.py`, config `configs/thesis.yaml`).

| Thesis section | Code |
|---|---|
| 4.1 Dataset + chunked preprocessing, schema checks | `iotsec/data/` |
| 3.2 Directed IoT communication graph, Eq. 3.1–3.2, edge/node tables | `iotsec/graph/build.py` |
| 3.3 Log weights Eq. 3.3–3.4, weighted METIS k-way, edge cut Eq. 3.5 | `iotsec/graph/partition.py` |
| 3.3.2 Per-partition directed graphs, boundary edges | `Partition.boundary_table` |
| 3.4 Local SIR per cluster, seed strategies, logs | `iotsec/epidemic/local_sir.py` |
| 3.4.3 Inter-cluster exposure (I→S across boundary edges) | `local_sir.exposure_analysis` |
| 3.5 / 4.1.1–4.1.3 GraphSAGE (12 inputs incl. state one-hot), persistence benchmark | `iotsec/detect/graphsage_thesis.py` |
| 4.1.4 Frozen 32-d embeddings, label y = 1 iff s(t+1) = I | `graphsage_thesis.compute_embeddings` |
| 4.1.5–4.1.6 DQN-like one-step bandit (±1, γ=0) vs supervised vs persistent baseline, per cluster | `iotsec/agents/bandit.py` |

**Not implemented (the draft does not specify them yet):** Sec 4.2 cross-edge traffic classification
(normal / suspicious / propagation) and the global model + joint decision of Fig. 3.1.

**Parked** (files start with a `# PARKED` header; kept in the repo, not run): gateways with CPU budgets,
Tier 0/1/2 detectors, emission model, global SIR with responses, Gymnasium env, DDQN allocator,
baselines, cost profiling, overlay topology, sensitivity arms — `parked/main_extended.ipynb`,
`configs/default.yaml`, `scripts/run.py`. Re-enable a piece only after the team decides and its
evidence is listed in `docs/EVIDENCE.md`.

Known issues of the draft that the code reproduces on purpose (to be discussed, not silently fixed):
the GraphSAGE input contains the current simulated state (compare against the persistence benchmark),
clusters are simulated independently (cut edges carry no infection), and the γ=0 bandit is equivalent
to supervised classification with a ±1 reward.
