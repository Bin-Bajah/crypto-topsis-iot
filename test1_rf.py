"""Test 1b: baseline Random Forest, following the authors' ML Models.ipynb."""
import re, sys
from pathlib import Path
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, matthews_corrcoef)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

BASE = Path.home() / "Desktop" / "crypto_project"
DATA = BASE / "authors_release" / "esm3_output"
OUT = BASE / "test1"
OUT.mkdir(exist_ok=True)

SIZES = ["0.0078125", "2", "3", "900", "1024", "5120"]
PRIO = ["Duration Priority", "RAM Usage Priority", "ROM Usage Priority", "Battery Usage Priority"]
ORDERS = [("Duration_RAM_ROM_Battery", [4, 3, 2, 1]), ("RAM_ROM_Battery_Duration", [1, 4, 3, 2]),
          ("ROM_Battery_Duration_RAM", [2, 1, 4, 3]), ("Battery_Duration_RAM_ROM", [3, 2, 1, 4])]
TARGET = "Algorithm Used (Performance)"
EXPECTED = {"Infeasible": 160920, "Speck128": 124416, "AES-GCM": 46656, "Simon128": 18144,
            "ChaCha20-Poly1305": 7776, "ECC+AES-GCM": 5184, "Ascon128": 5184, "Ascon128a": 4968}
DROP = ["No.", "No. of iterations (Encrypt)", "No. of iterations (Decrypt)", "Repeats (Encrypt)",
        "Repeats (Decrypt)", "Algorithm Used", "Feasibility (Enc)", "Feasibility (Dec)",
        "Enc Weighted Score", "Dec Weighted Score", "Total Weighted Score", "Feasibility (Perf)",
        "Best Performance Algorithm"]
for side in ("Enc", "Dec"):
    DROP += [f"{side} IoT {m}" for m in ("Time (s)", "RAM Usage (MB)", "RAM Feasibility",
             "ROM Usage (MB)", "ROM Feasibility", "Battery Usage (mAh)",
             "Remaining Battery (mAh)", "Battery Feasibility")]
    for m in ("Time (s)", "RAM Usage (MB)", "ROM Usage (MB)", "Battery Usage (mAh)"):
        DROP += [f"Scaled {side} IoT {m}", f"Inverted Scaled {side} IoT {m}"]

def key(name):
    return re.sub(r"usage|[^a-z0-9.]", "", name.lower())

files = {key(p.stem): p for p in DATA.rglob("summary_best_config_*.csv")}
parts = []
for order, values in ORDERS:
    for size in SIZES:
        k = key(f"summary_best_config_{size}_{order}")
        if k not in files:
            sys.exit(f"STOP: missing file for size {size}, order {order}")
        d = pd.read_csv(files[k])
        d = d[d["Best Performance Algorithm"] == 1].copy()
        for col, v in zip(PRIO, values):
            d[col] = v
        parts.append(d)
    print("read", order, flush=True)
df = pd.concat(parts, ignore_index=True)

counts = df[TARGET].value_counts().to_dict()
if counts != EXPECTED:
    sys.exit(f"STOP: label counts differ: {counts}")

cols = list(df.columns)
i = cols.index("No.") + 1
df = df[cols[:i] + PRIO + cols[i:-4]]
df = df.drop(columns=DROP)
df = df.drop(columns=[c for c in df.columns if df[c].nunique(dropna=False) in (1, len(df))])
X, y = df.drop(columns=TARGET), df[TARGET]
num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
cat = [c for c in X.columns if c not in num]
print(f"{len(X)} rows, {X.shape[1]} features: {list(X.columns)}")

rows = []
for seed in (42, 50):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    model = Pipeline([
        ("prep", ColumnTransformer([("num", MinMaxScaler(), num),
                                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])),
        ("clf", RandomForestClassifier(random_state=42, n_jobs=-1))])
    pred = model.fit(Xtr, ytr).predict(Xte)
    rows.append({"split_seed": seed, "train": len(Xtr), "test": len(Xte),
                 "errors": int((pred != yte).sum()),
                 "accuracy": accuracy_score(yte, pred),
                 "balanced_accuracy": balanced_accuracy_score(yte, pred),
                 "macro_f1": f1_score(yte, pred, average="macro"),
                 "weighted_f1": f1_score(yte, pred, average="weighted"),
                 "mcc": matthews_corrcoef(yte, pred), "sklearn": sklearn.__version__})
    labels = list(model.classes_)
    pd.DataFrame(confusion_matrix(yte, pred, labels=labels), index=labels, columns=labels
                 ).to_csv(OUT / f"rf_confusion_seed{seed}.csv")
    (OUT / f"rf_report_seed{seed}.txt").write_text(classification_report(yte, pred, digits=6))
    print(rows[-1], flush=True)

pd.DataFrame(rows).to_csv(OUT / "rf_results.csv", index=False)
print("Saved to", OUT)
