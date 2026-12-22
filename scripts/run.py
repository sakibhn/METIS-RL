# PARKED - not part of the thesis draft (Ch. 3-4). Kept for later decisions; NOT used by METIS-RL.ipynb or
# iotsec/experiments/thesis_pipeline.py. See docs/SCOPE.md.
"""CLI: python scripts/run.py --config configs/default.yaml --stages graph,partition --set seed=3 epidemic.gamma=0.3"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from iotsec.config import load_config, seed_everything  # noqa: E402
from iotsec.experiments.pipeline import STAGES, Pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--stages", default=",".join(STAGES), help=f"comma list from {STAGES}")
    ap.add_argument("--force", default="", help="comma list of stages to recompute")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides key=value")
    a = ap.parse_args()
    over = list(a.set) + ([f"seed={a.seed}"] if a.seed is not None else [])
    cfg = load_config(a.config, over)
    seed_everything(cfg["seed"])
    Pipeline(cfg, force=set(filter(None, a.force.split(",")))).run(a.stages.split(","))


if __name__ == "__main__":
    main()
