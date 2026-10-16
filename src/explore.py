"""Exploration of CIC-UNSW-NB15 for the Laya study.
Usage: python explore.py DATA_DIR   (expects Data.csv, Label.csv, optionally CICFlowMeter_out.csv, Readme.txt)
"""
import sys, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

d = Path(sys.argv[1])
out = {}

def section(t):
    print(f"\n=== {t} ===", flush=True)

section("readme")
if (d / "Readme.txt").exists():
    print((d / "Readme.txt").read_text(errors="replace")[:2000])

section("load")
X = pd.read_csv(d / "Data.csv", low_memory=False)
y = pd.read_csv(d / "Label.csv")
print("Data.csv", X.shape, "Label.csv", y.shape)
assert len(X) == len(y), "Data/Label row counts differ"
y = y.iloc[:, 0]
X.columns = [c.strip() for c in X.columns]
out["shape"] = list(X.shape)
out["label_counts"] = y.value_counts().sort_index().to_dict()
print("label counts:", out["label_counts"])

section("schema")
print(X.dtypes.value_counts().to_string())
id_pat = re.compile(r"(flow.?id|src.?ip|dst.?ip|source.?ip|destination.?ip|\bip\b|port|timestamp)", re.I)
ids = [c for c in X.columns if id_pat.search(c)]
obj = [c for c in X.columns if X[c].dtype == object]
print("identifier-like columns:", ids)
print("non-numeric columns:", obj)
out["columns"] = list(X.columns)
out["identifier_cols"] = ids

section("timestamps")
ts_col = next((c for c in X.columns if "timestamp" in c.lower()), None)
if ts_col:
    ts = pd.to_datetime(X[ts_col], errors="coerce", dayfirst=True)
    print("parsed", ts.notna().mean().round(4), "range", ts.min(), "->", ts.max())
    day = ts.dt.date
    tab = pd.crosstab(day, y)
    print(tab.to_string())
    out["per_day"] = {str(k): v for k, v in tab.sum(axis=1).items()}
else:
    print("no timestamp column")

section("hygiene")
num = X.drop(columns=[c for c in set(ids) | set(obj) if c in X.columns]).apply(pd.to_numeric, errors="coerce")
nan = num.isna().sum(); inf = np.isinf(num).sum()
print("cols with NaN:", nan[nan > 0].to_dict())
print("cols with inf:", inf[inf > 0].to_dict())
const = [c for c in num.columns if num[c].nunique(dropna=False) <= 1]
print("constant cols:", const)
dup_all = X.duplicated().sum()
feat = num.drop(columns=const)
dup_feat = feat.duplicated().sum()
g = pd.concat([feat, y.rename("_y")], axis=1)
conflict = g.groupby(list(feat.columns), dropna=False)["_y"].nunique()
n_conflict = int((conflict > 1).sum())
print(f"duplicate rows (all cols): {dup_all}; duplicate feature vectors: {dup_feat}; feature vectors with conflicting labels: {n_conflict}")
out.update(nan_cols=nan[nan > 0].to_dict(), inf_cols=inf[inf > 0].to_dict(), constant_cols=const,
           dup_rows=int(dup_all), dup_feature_vectors=int(dup_feat), conflicting_label_groups=n_conflict)

section("single-feature leakage probe (binary, depth-3 tree, AUROC on 30% holdout)")
benign = y.value_counts().idxmax()  # benign is the 80% class
yb = (y != benign).astype(int)
F = feat.replace([np.inf, -np.inf], np.nan).fillna(-1)
tr, te = train_test_split(np.arange(len(F)), test_size=0.3, random_state=0, stratify=yb)
aucs = {}
for c in F.columns:
    m = DecisionTreeClassifier(max_depth=3, random_state=0).fit(F.iloc[tr][[c]], yb.iloc[tr])
    aucs[c] = roc_auc_score(yb.iloc[te], m.predict_proba(F.iloc[te][[c]])[:, 1])
top = sorted(aucs.items(), key=lambda kv: -kv[1])[:15]
for c, a in top:
    print(f"  {a:.4f}  {c}")
out["single_feature_auc_top15"] = dict(top)

section("xgboost importance (quick, binary)")
import xgboost as xgb
m = xgb.XGBClassifier(n_estimators=200, max_depth=6, tree_method="hist", n_jobs=-1).fit(F.iloc[tr], yb.iloc[tr])
p = m.predict_proba(F.iloc[te])[:, 1]
out["xgb_quick_auc"] = float(roc_auc_score(yb.iloc[te], p))
fpr_order = np.sort(p[yb.iloc[te].values == 0])[::-1]
for target in (0.01, 0.001):
    thr = fpr_order[int(target * len(fpr_order))]
    tpr = float((p[yb.iloc[te].values == 1] > thr).mean())
    out[f"xgb_quick_tpr_at_{target}"] = tpr
print("quick XGBoost AUROC", round(out["xgb_quick_auc"], 4), "TPR@1%FPR", round(out["xgb_quick_tpr_at_0.01"], 4), "TPR@0.1%FPR", round(out["xgb_quick_tpr_at_0.001"], 4))
imp = pd.Series(m.feature_importances_, index=F.columns).sort_values(ascending=False)
out["xgb_importance_order"] = list(imp.index)
print(imp.head(20).round(4).to_string())

section("token cost of serialised flows (Laya tokenizer)")
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("convaiinnovations/laya")
    sample = F.sample(2000, random_state=0)
    def ser(row, cols):
        return "; ".join(f"{c}={row[c]:.4g}" for c in cols)
    res = {}
    for k in (10, 20, 40, len(F.columns)):
        cols = list(imp.index[:k])
        lens = [len(tok(ser(r, cols))["input_ids"]) for _, r in sample.iterrows()]
        res[k] = {"mean": float(np.mean(lens)), "p95": float(np.percentile(lens, 95))}
        print(f"  top-{k} features: mean {res[k]['mean']:.0f} tokens, p95 {res[k]['p95']:.0f}")
    out["token_cost"] = res
except Exception as e:
    print("tokenizer step skipped:", e)

section("full CICFlowMeter_out.csv")
full = d / "CICFlowMeter_out.csv"
if full.exists():
    hdr = [c.strip() for c in pd.read_csv(full, nrows=0).columns]
    counts = pd.read_csv(full, usecols=lambda c: c.strip().lower() == "label").iloc[:, 0].value_counts()
    print(counts.to_string())
    out["full_counts"] = counts.to_dict()
    out["full_columns_match"] = hdr[: len(X.columns)] == list(X.columns)

Path("results/explore_report.json").write_text(json.dumps(out, indent=2, default=str))
print("\nwrote explore_report.json")
