"""Read one of the authors' summary files into (profiles, 16 algorithms) arrays."""
import re
import numpy as np
import pandas as pd
import config as cfg
from security_score import ALGOS

def _key(s):
    return re.sub(r"usage|[^a-z0-9.]", "", str(s).lower())

def find_file(size, order):
    files = {_key(p.stem): p for p in cfg.DATA.rglob("summary_best_config_*.csv")}
    k = _key(f"summary_best_config_{size}_{order}")
    if k not in files:
        raise SystemExit(f"STOP: missing file for size {size}, order {order}")
    return files[k]

def _flag(col):
    words = {"1": True, "1.0": True, "true": True, "yes": True, "feasible": True,
             "0": False, "0.0": False, "false": False, "no": False,
             "infeasible": False, "not feasible": False}
    out = col.astype(str).str.strip().str.lower().map(words)
    if out.isna().any():
        raise SystemExit(f"STOP: unknown values in '{col.name}': {col.unique()[:6]}")
    return out.astype(bool)

def load(size, order):
    d = pd.read_csv(find_file(size, order))
    names = {_key(a): i for i, a in enumerate(ALGOS)}
    d["_a"] = d["Algorithm Used"].map(lambda s: names.get(_key(s)))
    if d["_a"].isna().any():
        raise SystemExit(f"STOP: unknown algorithm names: {d['Algorithm Used'].unique()}")
    d = d.sort_values(cfg.HARDWARE + ["_a"], kind="stable").reset_index(drop=True)
    n = len(d) // 16
    if len(d) != n * 16 or n != cfg.N_HARDWARE or not (
            d["_a"].to_numpy().reshape(n, 16) == np.arange(16)).all() or \
            len(d[cfg.HARDWARE].drop_duplicates()) != n:
        raise SystemExit("STOP: expected 16 algorithm rows for every hardware profile")
    def get(c):
        return d[c].to_numpy(float).reshape(n, 16)
    x = np.stack([
        get("Enc IoT Time (s)") + get("Dec IoT Time (s)"),
        np.maximum(get("Enc IoT RAM Usage (MB)"), get("Dec IoT RAM Usage (MB)")),
        get("Enc IoT ROM Usage (MB)") + get("Dec IoT ROM Usage (MB)"),
        get("Enc IoT Battery Usage (mAh)") + get("Dec IoT Battery Usage (mAh)")], axis=2)
    feasible = (_flag(d["Feasibility (Enc)"]) & _flag(d["Feasibility (Dec)"])).to_numpy().reshape(n, 16)
    if not np.isfinite(x[feasible]).all():
        raise SystemExit("STOP: missing values among feasible algorithms")
    best = d[d["Best Performance Algorithm"] == 1]
    if len(best) != n:
        raise SystemExit("STOP: expected one published label per hardware profile")
    profiles = best[cfg.HARDWARE].reset_index(drop=True)
    ng = best["Algorithm Used (Performance)"].astype(str).to_numpy()
    if not ((ng == "Infeasible") == ~feasible.any(axis=1)).all():
        raise SystemExit("STOP: feasibility disagrees with the published 'Infeasible' labels")
    return x, feasible, profiles, ng
