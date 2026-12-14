"""Singing-gate helpers used by apply_edur.py:
feats(name) reads the per-file gate descriptors (data/features/g2_<name>.csv, from g2_feats.py);
g2(df) applies the frozen gate (systems/sing_detector_g2.json; same as system/singing_gate.json);
members() lists the supervised members that have scores on all dev proxy conditions.
"""
import json, sys
import numpy as np, pandas as pd, yaml
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CONDS = ["pvoc", "world", "sing", "psola", "psing", "psing_m"]  # psing/psing_m are in-sample for g2 (its fitting data)
HELD = ["pvoc", "world", "sing", "psola"]
D2 = json.load(open(ROOT / "systems/sing_detector_g2.json")); FE = D2["feats"]


def feats(name):
    return pd.read_csv(ROOT / f"data/features/g2_{name}.csv").set_index("file_id")


def g2(df):
    E = df.reindex(columns=FE).values; E = np.where(np.isfinite(E), E, D2["median"])
    return 1 / (1 + np.exp(-(((E - D2["mean"]) / D2["scale"]) @ np.array(D2["coef"]) + D2["intercept"])))


def members():
    m = yaml.safe_load(open(ROOT / "systems/stress/members_base16.yaml"))
    out = {}
    for k, v in m.items():
        f = ROOT / v[0]; sd = ROOT / "systems/stress/dev" / k
        if f.exists() and all((sd / f"{c}.csv").exists() for c in CONDS):
            out[k] = (f, sd)
    return out
