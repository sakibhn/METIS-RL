# METIS-RL — hierarchical GNN-RL botnet detection on partitioned IoT networks

Code for the thesis *"Enhancing IoT Security using Reinforcement Learning"* (University of Dhaka).
**Active scope = thesis draft Chapter 3–4, implemented as written** — see [docs/SCOPE.md](docs/SCOPE.md).
Sources for every component: [docs/EVIDENCE.md](docs/EVIDENCE.md).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sakibhn/METIS-RL/blob/main/METIS-RL.ipynb)

## File tree

```
METIS-RL/
├── METIS-RL.ipynb                  ← the only file you open (local or Colab)
├── README.md
├── CLAUDE.md                       design notes for the coding assistant
├── requirements.txt
├── .gitignore
├── configs/
│   ├── thesis.yaml                 ← all thesis parameters (draft values vs our choices marked)
│   └── default.yaml                (parked: extended design)
├── docs/
│   ├── SCOPE.md                    what runs vs what is parked
│   └── EVIDENCE.md                 component → reference audit
├── iotsec/                         the Python package
│   ├── __init__.py
│   ├── config.py                   YAML config, overrides, seeds, paths
│   ├── data/                       Sec 4.1
│   │   ├── schema.py               5% and headerless full BoT-IoT layouts
│   │   ├── loader.py               chunked CSV (parquet-ready) reader
│   │   └── ingest.py               one streaming pass → edge table
│   ├── graph/                      Sec 3.2–3.3
│   │   ├── build.py                directed IP graph, node/edge tables
│   │   └── partition.py            log weights, weighted METIS k-way, boundary edges
│   ├── epidemic/
│   │   ├── local_sir.py            Sec 3.4 local SIR per cluster + exposure analysis
│   │   └── sir.py                  (parked)
│   ├── detect/
│   │   ├── graphsage_thesis.py     Sec 3.5, 4.1.1–4.1.4 GraphSAGE + embeddings
│   │   └── tier0.py, tier1_graphsage.py, tier2.py, boundary.py   (parked)
│   ├── agents/
│   │   ├── bandit.py               Sec 4.1.5–4.1.6 DQN-like bandit, supervised, persistent baseline
│   │   └── baselines.py, ddqn.py   (parked)
│   ├── experiments/
│   │   ├── thesis_pipeline.py      ← staged, cached thesis pipeline
│   │   └── pipeline.py, datagen.py, evaluate.py, report.py, stats.py   (parked)
│   ├── emission/  env/  profiling/ (parked)
├── scripts/
│   ├── run_thesis.py               CLI for the thesis pipeline
│   └── run.py                      (parked)
├── tests/test_core.py              (parked design tests)
├── parked/                         old notebook of the extended design
├── tools/pack_for_colab.ps1        zips the folder for a manual Drive upload
└── runs/                           outputs (created automatically, not in git)
```

## Run on Google Colab

**Route A — from GitHub (recommended, nothing to upload except data)**
1. Upload the BoT-IoT CSV files to Google Drive: `MyDrive/BoT-IoT-5pct/reduced_data_1.csv …`
2. Click the *Open in Colab* badge above (or Colab → File → Open notebook → GitHub → `sakibhn/METIS-RL`).
3. Run the cells top to bottom. Cell 0 clones the repo; cell 1 mounts Drive and copies the CSVs to the VM.
   Results are saved to `MyDrive/METIS-RL-runs/`.

**Route B — upload the folder to Drive yourself**
1. Upload the whole `METIS-RL/` folder (tree above, without `runs/`) to `MyDrive/METIS-RL/`
   (drag-and-drop the folder on drive.google.com, or `.\tools\pack_for_colab.ps1` and upload/unzip the zip).
2. Upload the CSVs to `MyDrive/BoT-IoT-5pct/`.
3. Open `MyDrive/METIS-RL/METIS-RL.ipynb` in Colab, set `CODE_SOURCE = "drive"` in cell 0, run all.

**Sharing with teammates:** add them as collaborators on GitHub (repo → Settings → Collaborators) and share the
Drive data folder. If Drive mounting is not available (e.g. some VS Code Colab setups), share the data folder
"anyone with the link", set `DATA_SOURCE = "gdown"` and paste the folder link in cell 1.

## Run locally

```bash
pip install -r requirements.txt       # pymetis is optional on Windows (a fallback partitioner is used)
python scripts/run_thesis.py --set paths.raw_dir="E:/BoT-Iot 5%/BoT-Iot 5%"
```

## Full BoT-IoT

Set `data.file_glob: "UNSW_2018_IoT_Botnet_Dataset_*.csv"` in `configs/thesis.yaml`. Those files have no header and
35 columns; the loader detects this and applies the official column names. Memory stays O(#edges).

## Outputs (`runs/thesis/`)

`graph/k_sweep.csv` · `partition/report.json`, `boundary_edges.csv` · `sir/states.npz`, `infection_log.csv`,
`recovery_log.csv`, `node_state_log.parquet`, `boundary_exposure.csv` · `results/graphsage_test.csv`,
`classifier_per_cluster.csv`, `bandit_training.csv` · `models/`.
