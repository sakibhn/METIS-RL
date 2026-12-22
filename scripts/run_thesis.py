"""CLI for the thesis pipeline (Chapter 3-4 only).
python scripts/run_thesis.py --stages local_sir,graphsage --set sir.episodes=50 graphsage.epochs=20"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from iotsec.config import ROOT, load_config, seed_everything  # noqa: E402
from iotsec.experiments.thesis_pipeline import STAGES, ThesisPipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "thesis.yaml"))
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--force", default="")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, list(a.set) + ([f"seed={a.seed}"] if a.seed is not None else []))
    seed_everything(cfg["seed"])
    ThesisPipeline(cfg, force=set(filter(None, a.force.split(",")))).run(a.stages.split(","))


if __name__ == "__main__":
    main()
