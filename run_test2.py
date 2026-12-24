"""Test 2: security-aware TOPSIS re-ranking and sensitivity analysis."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import config as cfg
from data_loader import load
from security_score import ALGOS, SCORE, AEAD, table
from topsis import topsis, choose, self_test

def spearman(a, b, feasible):
    ra = rankdata(np.where(feasible, a, np.inf), axis=1)
    rb = rankdata(np.where(feasible, b, np.inf), axis=1)
    k = feasible.sum(axis=1, keepdims=True)
    ra = np.where(feasible, ra - (k + 1) / 2, 0)
    rb = np.where(feasible, rb - (k + 1) / 2, 0)
    den = np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
    r = np.divide((ra * rb).sum(1), den, out=np.full(len(den), np.nan), where=den > 0)
    return r[(k[:, 0] >= 3) & ~np.isnan(r)]

def non_aead(labels):
    rec = labels[labels != "Infeasible"]
    return 100 * np.mean([not AEAD[a] for a in rec])

def main():
    self_test()
    cfg.OUT.mkdir(parents=True, exist_ok=True)
    table().to_csv(cfg.OUT / "security_scores.csv")
    names = np.array(ALGOS + ["Infeasible"])
    benefit = np.array([False, False, False, False, True])
    labels = {s: [] for s in ["ng"] + list(cfg.SCHEMES)}
    ties = dict.fromkeys(cfg.SCHEMES, 0)
    rho = {p: [] for p in combinations(cfg.SCHEMES, 2)}
    base = []
    first = True
    for order, scores in cfg.ORDERS.items():
        for size in cfg.SIZES:
            x, feas, prof, ng = load(size, order)
            n = len(ng)
            sec = np.broadcast_to(SCORE, (n, 16))
            full = np.concatenate([x, sec[:, :, None]], axis=2)
            prof.insert(0, "Data Size", float(size))
            prof.insert(0, "hardware_id", np.arange(n))
            for col, v in zip(cfg.PRIO, scores):
                prof[col] = v
            base.append(prof)
            labels["ng"].append(ng)
            close = {}
            for name, ws in cfg.SCHEMES.items():
                w = [(1 - ws) * s / 10 for s in scores] + [ws]
                c = topsis(full, w, benefit, feas)
                pick, t = choose(c, sec, x[:, :, 0])
                ties[name] += t
                close[name] = c
                labels[name].append(names[pick])
                out = prof[["hardware_id", "Data Size"] + cfg.PRIO].copy()
                out["label"] = names[pick]
                out = pd.concat([out, pd.DataFrame(c, columns=ALGOS)], axis=1)
                out.to_csv(cfg.OUT / f"closeness_{name}.csv", index=False,
                           mode="w" if first else "a", header=first)
            first = False
            for a, b in rho:
                rho[(a, b)].append(spearman(close[a], close[b], feas))
            print("done", order, size, flush=True)

    labels = {k: np.concatenate(v) for k, v in labels.items()}
    counts = pd.Series(labels["ng"]).value_counts().to_dict()
    if counts != cfg.EXPECTED_NG:
        raise SystemExit(f"STOP: published label counts differ: {counts}")
    profiles = pd.concat(base, ignore_index=True)
    for k, v in labels.items():
        profiles[f"label_{k}"] = v
    profiles.to_csv(cfg.OUT / "labels.csv", index=False)

    dist = pd.DataFrame({k: pd.Series(v).value_counts() for k, v in labels.items()}).fillna(0).astype(int)
    dist.to_csv(cfg.OUT / "label_distribution.csv")
    ng, ok = labels["ng"], labels["ng"] != "Infeasible"
    rows = [{"scheme": "ng", "non_aead_pct": non_aead(ng)}]
    for s in cfg.SCHEMES:
        rows.append({"scheme": s, "non_aead_pct": non_aead(labels[s]),
                     "rsr_all_pct": 100 * np.mean(labels[s] != ng),
                     "rsr_feasible_pct": 100 * np.mean(labels[s][ok] != ng[ok]), "ties": ties[s]})
    summary = pd.DataFrame(rows)
    summary.to_csv(cfg.OUT / "rsr_nonaead.csv", index=False)
    pd.crosstab(ng, labels["balanced"], rownames=["Ng"], colnames=["balanced"]
                ).to_csv(cfg.OUT / "crosstab_ng_balanced.csv")
    stab = []
    for (a, b), parts in rho.items():
        r = np.concatenate(parts)
        stab.append({"pair": f"{a} vs {b}", "profiles": len(r), "mean_rho": r.mean(),
                     "median_rho": np.median(r), "pct_rho_ge_0.8": 100 * np.mean(r >= 0.8),
                     "label_agreement_pct": 100 * np.mean(labels[a] == labels[b])})
    stab = pd.DataFrame(stab)
    stab.to_csv(cfg.OUT / "ranking_stability.csv", index=False)
    print("\n", dist.to_string(), "\n\n", summary.round(3).to_string(index=False),
          "\n\n", stab.round(4).to_string(index=False), "\n\nSaved to", cfg.OUT)

if __name__ == "__main__":
    main()
