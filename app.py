"""Streamlit app. Loads saved results; it does not rerun Test 3."""
import io
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
import charts
import config as cfg
from data_loader import load
from security_score import ALGOS, SCORE, AEAD, table
from topsis import topsis

FEATURES = ["Data Size"] + cfg.HARDWARE + cfg.PRIO
SOURCES = {"C1": "Ng et al. (2025) code; NIST SP 800-38D; RFC 8439; NIST SP 800-232",
           "C2": "NIST SP 800-57 Part 1 Rev. 5",
           "C3": "FIPS 197; SP 800-38D; SP 800-232; RFC 8439; ISO/IEC 29192-2; Ashur and Luykx (2021)",
           "C4": "NIST IR 8105; NIST PQC call for proposals; FIPS 203"}

@st.cache_data
def labels():
    return pd.read_csv(cfg.OUT / "labels.csv")

@st.cache_data
def summary_file(size, order):
    return load(size, order)

@st.cache_resource
def demo_model():
    d = labels()
    return Pipeline([("scale", MinMaxScaler()), ("rf", RandomForestClassifier(
        n_estimators=100, random_state=1, n_jobs=-1))]).fit(d[FEATURES].to_numpy(float),
                                                            d["label_balanced"])

def chart(fig, name):
    st.pyplot(fig)
    png = io.BytesIO()
    fig.savefig(png, format="png", dpi=200)
    st.download_button("Download PNG", png.getvalue(), f"{name}.png", key=name)

def csv(path, title, **kw):
    st.subheader(title)
    st.dataframe(pd.read_csv(path, **kw))
    st.download_button("Download CSV", path.read_bytes(), path.name, key=str(path))

st.title("Security-aware cryptographic algorithm recommendation")
pages = ["1 Dataset", "2 Security and weights", "3 Compare recommendation", "4 Shift and sensitivity",
         "5 Generalisation", "6 Statistics", "7 Literature and new device", "8 Export"]
page = st.sidebar.radio("Module", pages)[0]
T3 = cfg.BASE / "test3"
ws = st.session_state.get("ws", 0.5)

if page == "1":
    d = labels()
    st.metric("Device profiles", f"{len(d):,}")
    st.metric("Hardware profiles", f"{d['hardware_id'].nunique():,}")
    chart(charts.label_distribution(["ng"]), "ng_label_distribution")
elif page == "2":
    st.dataframe(table())
    for k, v in SOURCES.items():
        st.write(f"**{k}:** {v}")
    st.info("TWINE's key as implemented is about 95 bits (105 in the hybrid). SIMON and SPECK appear "
            "in ISO/IEC 29167-21 and -22. Scores are unchanged.")
    choice = st.radio("Weighting scheme", list(cfg.SCHEMES) + ["custom"], index=1)
    st.session_state["ws"] = cfg.SCHEMES[choice] if choice in cfg.SCHEMES else \
        st.slider("Security weight", 0.0, 1.0, ws, 0.05)
    st.write("Security weight in use:", st.session_state["ws"])
elif page == "3":
    order = st.selectbox("Priority order", list(cfg.ORDERS))
    size = st.selectbox("Data size", cfg.SIZES)
    x, feas, prof, ng = summary_file(size, order)
    i = int(st.number_input("Hardware profile ID", 0, len(ng) - 1, 0))
    st.dataframe(prof.iloc[[i]])
    st.write(f"**Ng recommendation:** {ng[i]}", "" if ng[i] == "Infeasible" or AEAD[ng[i]] else "(non-AEAD)")
    if not feas[i].any():
        st.warning("No algorithm is feasible for this profile.")
    else:
        full = np.concatenate([x[i:i + 1], SCORE[None, :, None]], axis=2)
        w = [(1 - ws) * s / 10 for s in cfg.ORDERS[order]] + [ws]
        c = topsis(full, w, np.array([False] * 4 + [True]), feas[i:i + 1])[0]
        rank = pd.DataFrame({"Algorithm": ALGOS, "Closeness": c, "Security": SCORE,
                             "Duration": x[i, :, 0], "AEAD": [AEAD[a] for a in ALGOS]})[feas[i]]
        st.write(f"TOPSIS ranking (security weight {ws})")
        st.dataframe(rank.sort_values(["Closeness", "Security", "Duration"],
                                      ascending=[False, False, True]), hide_index=True)
elif page == "4":
    csv(cfg.OUT / "rsr_nonaead.csv", "Shift rate and non-AEAD rate")
    chart(charts.non_aead(), "non_aead")
    csv(cfg.OUT / "crosstab_ng_balanced.csv", "Ng label against balanced label", index_col=0)
    csv(cfg.OUT / "ranking_stability.csv", "Ranking stability")
elif page == "5":
    for m in ("accuracy", "macro_f1", "mcc"):
        chart(charts.metric(m), m)
    csv(T3 / "generalisation_gap.csv", "Generalisation gap", index_col=0)
    s = st.selectbox("Label set", charts.SETS, index=2)
    for p in ("random", "grouped"):
        chart(charts.confusion(s, p), f"confusion_{s}_{p}")
elif page == "6":
    csv(T3 / "wilcoxon.csv", "Wilcoxon signed-rank tests with Holm correction")
    st.caption("25 paired folds. Folds from the same seed are not fully independent.")
elif page == "7":
    csv(cfg.BASE / "test1" / "rf_results.csv", "Our reproduction of the baseline")
    st.subheader("Reported by Ng et al. (2025)")
    st.write("AUC 1.00000; bias 0.00003; variance 0.00006; error 0.00008 (their Tables 16-19). "
             "Accuracy 0.999987, macro F1 0.999935 and MCC 0.99998 (read from their Figures 11-13).")
    st.subheader("New device (demonstration only)")
    d = labels()
    row = {f: st.number_input(f, value=float(d[f].median())) for f in FEATURES[:7]}
    order = st.selectbox("Priority order", list(cfg.ORDERS))
    row.update(zip(cfg.PRIO, cfg.ORDERS[order]))
    if st.button("Recommend"):
        model = demo_model()
        p = model.predict_proba(np.array([[row[f] for f in FEATURES]], float))[0]
        top = np.argsort(-p)[:3]
        st.success(model.classes_[top[0]])
        st.dataframe(pd.DataFrame({"Algorithm": model.classes_[top], "Probability": p[top]}), hide_index=True)
else:
    for folder in ("test1", "test2", "test3"):
        for path in sorted((cfg.BASE / folder).glob("*.csv")):
            if path.stat().st_size < 5_000_000:
                st.download_button(f"{folder}/{path.name}", path.read_bytes(), path.name, key=str(path))
    st.write("Charts: use the PNG buttons on each page, or run charts.py to save them all.")
