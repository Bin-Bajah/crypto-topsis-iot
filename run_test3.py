"""Test 3: random vs grouped evaluation, 4 label sets x 2 protocols x 25 folds. Resumable."""
import json, os, time
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import rankdata, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, matthews_corrcoef)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
import config as cfg
from security_score import AEAD

SETS = ["ng", "light", "balanced", "heavy"]
PROTOCOLS = ["random", "grouped"]
SEEDS = [1, 2, 3, 4, 5]
FEATURES = ["Data Size"] + cfg.HARDWARE + cfg.PRIO
TREES = 100

def make_folds(X, y, groups, out):
    """Same folds for all label sets; stratified on the Ng labels."""
    path = out / "fold_indices.npz"
    if path.exists():
        return dict(np.load(path))
    folds = {}
    for seed in SEEDS:
        for name, cv in (("random", StratifiedKFold(5, shuffle=True, random_state=seed)),
                         ("grouped", StratifiedGroupKFold(5, shuffle=True, random_state=seed))):
            ids = np.zeros(len(y), np.int8)
            for k, (_, te) in enumerate(cv.split(X, y, groups), 1):
                ids[te] = k
            folds[f"{name}_{seed}"] = ids
        print("folds made for seed", seed, flush=True)
    np.savez_compressed(path, **folds)
    return folds

def non_aead(labels):
    rec = labels[labels != "Infeasible"]
    return 100 * float(np.mean([not AEAD[a] for a in rec]))

def compare(a, b):
    d = np.round(np.asarray(a) - np.asarray(b), 12)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0, 1.0, 0.0, 0
    res = wilcoxon(d)
    r = rankdata(np.abs(d))
    effect = (r[d > 0].sum() - r[d < 0].sum()) / r.sum()
    return float(res.statistic), float(res.pvalue), float(effect), len(d)

def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty(len(p))
    adj[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return adj

def main():
    out = cfg.BASE / "test3"
    runs = out / "folds"
    runs.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(cfg.OUT / "labels.csv")
    hw = df.groupby("hardware_id")[cfg.HARDWARE].nunique()
    if not (hw == 1).all().all() or len(df[cfg.HARDWARE].drop_duplicates()) != cfg.N_HARDWARE \
            or not (df["hardware_id"].value_counts() == 24).all():
        raise SystemExit("STOP: hardware profile IDs are not consistent (expected 24 rows each)")
    X = df[FEATURES].to_numpy(float)
    groups = df["hardware_id"].to_numpy()
    folds = make_folds(X, df["label_ng"], groups, out)

    total, done = len(SETS) * 2 * 25, 0
    for seed in SEEDS:
        for fold in range(1, 6):
            for protocol in PROTOCOLS:
                test = folds[f"{protocol}_{seed}"] == fold
                train = ~test
                if protocol == "grouped" and set(groups[train]) & set(groups[test]):
                    raise SystemExit("STOP: leakage, a hardware profile is in train and test")
                for s in SETS:
                    done += 1
                    path = runs / f"{s}_{protocol}_{seed}_{fold}.json"
                    if path.exists():
                        continue
                    y = df[f"label_{s}"].to_numpy(str)
                    model = Pipeline([("scale", MinMaxScaler()), ("rf", RandomForestClassifier(
                        n_estimators=TREES, random_state=seed, n_jobs=-1))])
                    t0 = time.time()
                    model.fit(X[train], y[train])
                    t1 = time.time()
                    pred = model.predict(X[test])
                    t2 = time.time()
                    truth = y[test]
                    classes = sorted(set(y))
                    row = {"label_set": s, "protocol": protocol, "seed": seed, "fold": fold,
                           "accuracy": accuracy_score(truth, pred),
                           "macro_f1": f1_score(truth, pred, average="macro"),
                           "weighted_f1": f1_score(truth, pred, average="weighted"),
                           "mcc": matthews_corrcoef(truth, pred),
                           "non_aead_pct": non_aead(pred),
                           "train_s": t1 - t0, "predict_s": t2 - t1,
                           "classes": classes,
                           "confusion": confusion_matrix(truth, pred, labels=classes).tolist()}
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(row))
                    os.replace(tmp, path)
                    print(f"[{done}/{total}] {s} {protocol} seed {seed} fold {fold}"
                          f"  MCC {row['mcc']:.6f}  {t2 - t0:.0f}s", flush=True)

    rows = [json.loads(p.read_text()) for p in sorted(runs.glob("*.json"))]
    res = pd.DataFrame(rows).sort_values(["label_set", "protocol", "seed", "fold"])
    res.drop(columns=["classes", "confusion"]).to_csv(out / "per_fold.csv", index=False)
    metrics = ["accuracy", "macro_f1", "weighted_f1", "mcc", "non_aead_pct", "train_s", "predict_s"]
    summary = res.groupby(["label_set", "protocol"])[metrics].agg(["mean", "std"])
    summary.to_csv(out / "summary.csv")
    res.groupby(["label_set", "protocol", "seed"])[metrics].mean().to_csv(out / "seed_means.csv")
    mean = res.groupby(["label_set", "protocol"])[metrics].mean()
    gap = pd.DataFrame({m: mean.xs("random", level=1)[m] - mean.xs("grouped", level=1)[m]
                        for m in ["accuracy", "macro_f1", "mcc"]})
    gap.to_csv(out / "generalisation_gap.csv")

    per_class = []
    for (s, protocol), g in res.groupby(["label_set", "protocol"]):
        classes = g["classes"].iloc[0]
        cm = np.sum([np.array(c) for c in g["confusion"]], axis=0)
        pd.DataFrame(cm, index=classes, columns=classes).to_csv(out / f"confusion_{s}_{protocol}.csv")
        for i, c in enumerate(classes):
            tp, fp, fn = cm[i, i], cm[:, i].sum() - cm[i, i], cm[i].sum() - cm[i, i]
            per_class.append({"label_set": s, "protocol": protocol, "class": c,
                              "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                              "f1": 2 * tp / max(2 * tp + fp + fn, 1)})
    pd.DataFrame(per_class).to_csv(out / "per_class.csv", index=False)

    def get(s, protocol, m):
        g = res[(res.label_set == s) & (res.protocol == protocol)]
        return g.sort_values(["seed", "fold"])[m].to_numpy()
    tests = [(f"A: {s} MCC random vs grouped", get(s, "random", "mcc"), get(s, "grouped", "mcc"))
             for s in SETS]
    tests.append(("B: non-AEAD Ng vs balanced (grouped)",
                  get("ng", "grouped", "non_aead_pct"), get("balanced", "grouped", "non_aead_pct")))
    tests.append(("C: MCC Ng vs balanced (grouped)",
                  get("ng", "grouped", "mcc"), get("balanced", "grouped", "mcc")))
    stats = pd.DataFrame([dict(zip(["test", "statistic", "p_raw", "rank_biserial", "nonzero_pairs"],
                                   (name, *compare(a, b)))) for name, a, b in tests])
    stats["p_holm"] = holm(stats["p_raw"])
    stats["significant_0.05"] = stats["p_holm"] < 0.05
    stats.to_csv(out / "wilcoxon.csv", index=False)
    print("\n", mean[["accuracy", "macro_f1", "mcc", "non_aead_pct"]].round(6).to_string())
    print("\nGeneralisation gap\n", gap.round(6).to_string())
    print("\n", stats.to_string(index=False))
    print("\nscikit-learn", sklearn.__version__, "| Saved to", out)

if __name__ == "__main__":
    main()
