"""Config loading, dotted overrides, seeding and run-directory helpers."""
from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _parse_value(v: str) -> Any:
    try:
        return yaml.safe_load(v)
    except Exception:
        return v


def set_dotted(cfg: dict, key: str, value: Any) -> None:
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def get_dotted(cfg: dict, key: str, default=None):
    node = cfg
    for p in key.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


def load_config(path: str | os.PathLike | None = None, overrides: dict | list | None = None) -> dict:
    """Load YAML config and apply overrides.

    overrides: {"epidemic.gamma": 0.3} or ["epidemic.gamma=0.3", ...]
    """
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        items = overrides.items() if isinstance(overrides, dict) else (
            (s.split("=", 1)[0], _parse_value(s.split("=", 1)[1])) for s in overrides)
        for k, v in items:
            set_dotted(cfg, k, v)
    # relative work_dir is relative to the project root, so notebook and CLI agree
    wd = Path(cfg["paths"]["work_dir"])
    if not wd.is_absolute():
        wd = ROOT / wd
    cfg["paths"]["work_dir"] = str(wd)
    return cfg


def work_path(cfg: dict, *parts: str, mkdir: bool = True) -> Path:
    p = Path(cfg["paths"]["work_dir"]).joinpath(*parts)
    if mkdir:
        (p if p.suffix == "" else p.parent).mkdir(parents=True, exist_ok=True)
    return p


def ingest_path(cfg: dict) -> Path:
    d = cfg["paths"].get("ingest_dir")
    if not d:
        return work_path(cfg, "ingest")
    p = Path(d)
    if not p.is_absolute():
        p = ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def seed_everything(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
    return np.random.default_rng(seed)


def save_json(obj: Any, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=default)


def load_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def snapshot_config(cfg: dict) -> None:
    with open(work_path(cfg, "config_used.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(copy.deepcopy(cfg), f, sort_keys=False)
