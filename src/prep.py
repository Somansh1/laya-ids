"""Build deduplicated splits from CICFlowMeter_out.csv.
Usage: python prep.py DATA_DIR OUT_DIR
Writes OUT_DIR/flows.parquet (features + label + meta + split columns) and OUT_DIR/prep_report.json.
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd

data, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
SEED = 0
CLASSES = ["Benign", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode", "Worms"]
META = ["Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol", "Timestamp"]
rep = {}

df = pd.read_csv(data / "CICFlowMeter_out.csv", low_memory=False)
df.columns = [c.strip() for c in df.columns]
df["y"] = df.pop("Label").map({c: i for i, c in enumerate(CLASSES)})
assert df["y"].notna().all(), "unknown label string"
feats = [c for c in df.columns if c not in META + ["y"]]
const = [c for c in feats if df[c].nunique(dropna=False) <= 1]
feats = [c for c in feats if c not in const]
df[feats] = df[feats].replace([np.inf, -np.inf], np.nan)
rep.update(rows_raw=len(df), n_features=len(feats), constant_dropped=const,
           nan_rows=int(df[feats].isna().any(axis=1).sum()))
df = df.dropna(subset=feats)

# conflicting labels: identical feature vectors with different labels -> drop all of them
df["_h"] = pd.util.hash_pandas_object(df[feats], index=False).to_numpy()
nlab = df.groupby("_h", sort=False)["y"].transform("nunique")
rep["conflicting_rows_dropped"] = int((nlab > 1).sum())
df = df[nlab == 1]
# exact duplicates on features (label now identical within a group) -> keep first
before = df["y"].value_counts()
df = df.drop_duplicates(subset="_h", keep="first").drop(columns="_h").reset_index(drop=True)
after = df["y"].value_counts()
rep["dedup"] = {CLASSES[k]: {"before": int(before[k]), "after": int(after.get(k, 0))} for k in before.index}

df["ts"] = pd.to_datetime(df["Timestamp"], format="%d/%m/%Y %I:%M:%S %p", errors="coerce")
rep["ts_unparsed"] = int(df["ts"].isna().sum())
df["day"] = df["ts"].dt.date.astype(str)
rep["day_by_class"] = pd.crosstab(df["day"], df["y"].map(dict(enumerate(CLASSES)))).to_dict()

rng = np.random.default_rng(SEED)
att = df.index[df.y > 0].to_numpy()
ben = df.index[df.y == 0].to_numpy()

# Main split: all attacks + benign at 4:1 (mirrors the published 80/20), stratified 70/10/20.
# Benign not sampled into the main split forms the held-out benign pool for low-FPR estimates.
ben_main = rng.choice(ben, size=min(len(ben), 4 * len(att)), replace=False)
df["split_random"] = ""
for k in range(10):
    idx = np.intersect1d(np.concatenate([att, ben_main]), df.index[df.y == k])
    idx = rng.permutation(idx)
    a, b = int(0.7 * len(idx)), int(0.8 * len(idx))
    df.loc[idx[:a], "split_random"] = "train"
    df.loc[idx[a:b], "split_random"] = "val"
    df.loc[idx[b:], "split_random"] = "test"
df.loc[np.setdiff1d(ben, ben_main), "split_random"] = "benign_pool"

# Time split: Jan 22 + Feb 17 = train/val, Feb 18 (last day) = test.
# Attacks 90/10 train/val. Benign: train 4x train attacks; val keeps up to 100k benign so low-FPR
# thresholds are not set on a handful of samples; test 4x test attacks; leftover benign -> benign_pool.
days = sorted(d for d in df["day"].unique() if d != "NaT")
rep["days"] = days
df["split_time"] = "benign_pool"
df.loc[df.y > 0, "split_time"] = ""
early = df["day"].isin(days[:-1])
late = df["day"] == days[-1]
a_e = rng.permutation(df.index[early & (df.y > 0)].to_numpy())
n = int(0.9 * len(a_e))
df.loc[a_e[:n], "split_time"] = "train"
df.loc[a_e[n:], "split_time"] = "val"
b_e = rng.permutation(df.index[early & (df.y == 0)].to_numpy())
df.loc[b_e[:4 * n], "split_time"] = "train"
df.loc[b_e[4 * n:4 * n + 100_000], "split_time"] = "val"
a_l = df.index[late & (df.y > 0)].to_numpy()
df.loc[a_l, "split_time"] = "test"
b_l = rng.choice(df.index[late & (df.y == 0)].to_numpy(), size=4 * len(a_l), replace=False)
df.loc[b_l, "split_time"] = "test"

for s in ("split_random", "split_time"):
    rep[s] = pd.crosstab(df[s], df["y"].map(dict(enumerate(CLASSES)))).to_dict()

df.drop(columns=["ts"]).to_parquet(out / "flows.parquet", index=False)
(out / "features.json").write_text(json.dumps(feats))
(out / "prep_report.json").write_text(json.dumps(rep, indent=2, default=str))
print(json.dumps(rep, indent=1, default=str))

# token cost of serialised flows for Laya (offline tokenizer from HF cache)
try:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    snap = snapshot_download("convaiinnovations/laya", local_files_only=True)
    tok = AutoTokenizer.from_pretrained(f"{snap}/tokenizer")
    s = df[df.split_random == "train"].sample(2000, random_state=0)
    imp = json.loads(Path(sys.argv[3]).read_text())["xgb_importance_order"] if len(sys.argv) > 3 else feats
    imp = [c for c in imp if c in feats]
    res = {}
    for k in (10, 20, 40, len(feats)):
        cols = imp[:k]
        lens = [len(tok("; ".join(f"{c}={r[c]:.4g}" for c in cols))["input_ids"]) for _, r in s.iterrows()]
        res[k] = {"mean": float(np.mean(lens)), "p95": float(np.percentile(lens, 95))}
    print("token cost:", res)
    rep["token_cost"] = res
    (out / "prep_report.json").write_text(json.dumps(rep, indent=2, default=str))
except Exception as e:
    print("token cost skipped:", e)
