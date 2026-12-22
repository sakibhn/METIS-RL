"""Chunked flow-file reader (CSV now, parquet later) that yields canonical DataFrames."""
from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Iterator

import pandas as pd

from .schema import BOTIOT_5PCT_COLUMNS, NEEDED_RAW, SCHEMAS, canonicalize


def list_files(cfg: dict) -> list[str]:
    raw = cfg["paths"]["raw_dir"]
    files = sorted(glob.glob(os.path.join(raw, cfg["data"]["file_glob"])))
    if not files:
        raise FileNotFoundError(f"no files match {cfg['data']['file_glob']} in {raw}")
    return files


def _sniff(path: str) -> tuple[bool, str, int]:
    """-> (has_header, separator, n_columns) from the first line."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        first = f.readline()
    sep = ";" if first.count(";") > first.count(",") else ","
    cells = [c.strip().strip('"').lower() for c in first.rstrip("\r\n").split(sep)]
    has_header = "saddr" in cells or "src_ip" in cells
    return has_header, sep, len(cells)


def _resolve_schema(cfg: dict, path: str) -> dict:
    has_header, sep, ncol = _sniff(path)
    schema = cfg["data"].get("schema", "auto")
    if has_header:
        return {"header": 0, "names": None, "sep": sep}
    if schema == "auto":
        if ncol == len(SCHEMAS["botiot_full"]):
            schema = "botiot_full"
        elif ncol == len(BOTIOT_5PCT_COLUMNS):
            schema = "botiot_5pct"
        else:
            raise ValueError(f"{path}: headerless file with {ncol} columns; set data.schema or data.columns")
    names = cfg["data"].get("columns") or SCHEMAS[schema]
    return {"header": None, "names": names, "sep": sep}


def iter_chunks(cfg: dict, files: list[str] | None = None) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield (file_name, canonical_chunk). Honours data.max_rows across all files."""
    files = files or list_files(cfg)
    chunksize = int(cfg["data"]["chunksize"])
    max_rows = cfg["data"].get("max_rows")
    seen = 0
    fmt = cfg["data"].get("format", "csv")
    for path in files:
        name = Path(path).name
        if fmt == "parquet":
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(path)
            cols = [c for c in NEEDED_RAW if c in pf.schema.names] or None
            it = (b.to_pandas() for b in pf.iter_batches(batch_size=chunksize, columns=cols))
        else:
            spec = _resolve_schema(cfg, path)
            it = pd.read_csv(path, sep=spec["sep"], header=spec["header"], names=spec["names"],
                             usecols=lambda c: c in NEEDED_RAW, chunksize=chunksize,
                             dtype={"saddr": str, "daddr": str, "sport": str, "dport": str},
                             low_memory=False, on_bad_lines="warn")
        for raw in it:
            if max_rows is not None and seen >= max_rows:
                return
            if max_rows is not None:
                raw = raw.iloc[: max_rows - seen]
            seen += len(raw)
            yield name, canonicalize(raw)
