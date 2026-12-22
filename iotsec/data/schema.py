"""Flow-file schemas and canonicalisation.

Every loader maps raw files to one canonical flow schema:
    src, dst, ts, te, proto, sport, dport, pkts, bytes, dur, mean, stddev, rate, srate, drate,
    spkts, dpkts, sbytes, dbytes, label, category, subcategory

Supported raw layouts
- BoT-IoT 5% ("reduced_data_*.csv"): has a header, 46 columns.
- BoT-IoT full ("UNSW_2018_IoT_Botnet_Dataset_*.csv"): NO header, 35 columns (names from
  UNSW_2018_IoT_Botnet_Dataset_Feature_Names.csv), ports partly hex ("0x0303").
- Any file with a header that contains the BoT-IoT column names (e.g. the 10-best train/test sets).
Other datasets (CICIoT2023, IoT-23, CTU-13) get their own mapping in RENAMES later.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BOTIOT_FULL_COLUMNS = [
    "pkSeqID", "stime", "flgs", "proto", "saddr", "sport", "daddr", "dport", "pkts", "bytes",
    "state", "ltime", "seq", "dur", "mean", "stddev", "smac", "dmac", "sum", "min", "max",
    "soui", "doui", "sco", "dco", "spkts", "dpkts", "sbytes", "dbytes", "rate", "srate", "drate",
    "attack", "category", "subcategory",
]

BOTIOT_5PCT_COLUMNS = [
    "pkSeqID", "stime", "flgs", "flgs_number", "proto", "proto_number", "saddr", "sport", "daddr",
    "dport", "pkts", "bytes", "state", "state_number", "ltime", "seq", "dur", "mean", "stddev", "sum",
    "min", "max", "spkts", "dpkts", "sbytes", "dbytes", "rate", "srate", "drate", "TnBPSrcIP",
    "TnBPDstIP", "TnP_PSrcIP", "TnP_PDstIP", "TnP_PerProto", "TnP_Per_Dport", "AR_P_Proto_P_SrcIP",
    "AR_P_Proto_P_DstIP", "N_IN_Conn_P_DstIP", "N_IN_Conn_P_SrcIP", "AR_P_Proto_P_Sport",
    "AR_P_Proto_P_Dport", "Pkts_P_State_P_Protocol_P_DestIP", "Pkts_P_State_P_Protocol_P_SrcIP",
    "attack", "category", "subcategory",
]

SCHEMAS = {"botiot_full": BOTIOT_FULL_COLUMNS, "botiot_5pct": BOTIOT_5PCT_COLUMNS}

# raw name -> canonical name (BoT-IoT family)
RENAMES = {
    "saddr": "src", "daddr": "dst", "stime": "ts", "ltime": "te", "attack": "label",
}

CANONICAL = ["src", "dst", "ts", "te", "proto", "sport", "dport", "pkts", "bytes", "dur", "mean",
             "stddev", "rate", "srate", "drate", "spkts", "dpkts", "sbytes", "dbytes", "label",
             "category", "subcategory"]

# raw columns we actually need to read (saves memory on the 46-column files)
NEEDED_RAW = ["saddr", "daddr", "stime", "ltime", "proto", "sport", "dport", "pkts", "bytes", "dur",
              "mean", "stddev", "rate", "srate", "drate", "spkts", "dpkts", "sbytes", "dbytes",
              "attack", "category", "subcategory"]

PROTO_CODES = {"tcp": 0, "udp": 1, "icmp": 2, "arp": 3}  # everything else -> 4 (other)
N_PROTO = 5

# numeric per-flow features kept in the emission pools (all exist in every BoT-IoT layout)
FLOW_FEATS = ["proto_code", "dport", "pkts", "bytes", "dur", "mean", "stddev", "rate", "srate",
              "drate", "spkts", "dpkts", "sbytes", "dbytes"]


def parse_ports(s: pd.Series) -> pd.Series:
    """Ports may be ints, floats, '-1', hex strings ('0x0303') or empty. -> int64, unknown = -1."""
    num = pd.to_numeric(s, errors="coerce")
    bad = num.isna() & s.notna()
    if bad.any():
        def hx(x):
            x = str(x).strip()
            try:
                return int(x, 16) if x.lower().startswith("0x") else -1
            except ValueError:
                return -1
        num.loc[bad] = s.loc[bad].map(hx)
    return num.fillna(-1).astype(np.int64)


def canonicalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=RENAMES)
    missing = [c for c in CANONICAL if c not in df.columns]
    if missing:
        raise ValueError(f"flow file is missing canonical columns {missing}; add a mapping in iotsec/data/schema.py")
    out = df[CANONICAL].copy()
    out["src"] = out["src"].astype(str).str.strip()
    out["dst"] = out["dst"].astype(str).str.strip()
    out["sport"] = parse_ports(out["sport"])
    out["dport"] = parse_ports(out["dport"])
    for c in ["ts", "te", "pkts", "bytes", "dur", "mean", "stddev", "rate", "srate", "drate",
              "spkts", "dpkts", "sbytes", "dbytes"]:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)
    out["label"] = pd.to_numeric(out["label"], errors="coerce").fillna(0).astype(np.int8)
    p = out["proto"].astype(str).str.lower().str.strip()
    out["proto_code"] = p.map(PROTO_CODES).fillna(N_PROTO - 1).astype(np.int8)
    out["category"] = out["category"].astype(str)
    out["subcategory"] = out["subcategory"].astype(str)
    return out
