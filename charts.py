"""Charts built from the saved results. Run directly to save them as PNG."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import config as cfg

SETS = ["ng", "light", "balanced", "heavy"]

def t2(name, **kw):
    return pd.read_csv(cfg.OUT / name, **kw)

def t3(name, **kw):
    return pd.read_csv(cfg.BASE / "test3" / name, **kw)

def label_distribution(columns=SETS):
    d = t2("label_distribution.csv", index_col=0)[list(columns)]
    ax = d.plot.barh(figsize=(9, 6))
    ax.set_xlabel("Device profiles")
    ax.set_title("Label distribution")
    plt.tight_layout()
    return ax.figure

def non_aead():
    ax = t2("rsr_nonaead.csv").set_index("scheme")["non_aead_pct"].plot.bar(figsize=(7, 4), rot=0)
    ax.set_ylabel("Non-AEAD recommendations (%)")
    plt.tight_layout()
    return ax.figure

def metric(name):
    r = t3("per_fold.csv").groupby(["label_set", "protocol"])[name]
    mean, sd = r.mean().unstack().loc[SETS], r.std().unstack().loc[SETS]
    ax = mean.plot.bar(yerr=sd, capsize=3, figsize=(8, 4), rot=0)
    ax.set_ylim(max(0, (mean - sd).min().min() - .002), 1.001)
    ax.set_ylabel(name)
    ax.set_title(f"{name}: mean and SD over 25 folds (axis does not start at 0)")
    ax.legend(loc="lower left")
    plt.tight_layout()
    return ax.figure

def confusion(label_set, protocol):
    cm = t3(f"confusion_{label_set}_{protocol}.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{label_set}, {protocol} (summed over 25 folds)")
    plt.tight_layout()
    return fig

def all_charts():
    yield "label_distribution", label_distribution()
    yield "non_aead", non_aead()
    for m in ("accuracy", "macro_f1", "mcc"):
        yield m, metric(m)
    for s in SETS:
        for p in ("random", "grouped"):
            yield f"confusion_{s}_{p}", confusion(s, p)

if __name__ == "__main__":
    out = cfg.BASE / "charts"
    out.mkdir(exist_ok=True)
    for name, fig in all_charts():
        fig.savefig(out / f"{name}.png", dpi=200)
        plt.close(fig)
    print("Charts saved to", out)
