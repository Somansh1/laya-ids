"""SR-BH 2020 (HTTP requests, CAPEC multi-label): explore, clean and split.
Usage: python srbh_prep.py data/srbh/data_capec_multilabel.csv OUT_DIR
Writes OUT_DIR/requests.parquet (text, labels, split columns) and OUT_DIR/srbh_report.json.
The model input is the request only (method, URL, request headers, body): no IPs, ports,
timestamps or response fields, which a WAF would not have or which leak the outcome.
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
rep = {}
df = pd.read_csv(src, low_memory=False, dtype=str, keep_default_na=False)
import re
labels = [c for c in df.columns if re.match(r"^\d+ - ", c)]
L = df[labels].astype(int)
rep["rows_raw"] = len(df)
rep["label_counts"] = L.sum().to_dict()
rep["labels_per_row"] = L.sum(axis=1).value_counts().sort_index().to_dict()
normal = L["000 - Normal"] == 1
rep["normal_and_attack_label_rows"] = int((normal & (L.drop(columns="000 - Normal").sum(axis=1) > 0)).sum())
rep["no_label_rows"] = int((L.sum(axis=1) == 0).sum())

HDR = [("Host", "request_host"), ("User-Agent", "request_user_agent"), ("Referer", "request_referer"),
       ("Origin", "request_origin"), ("Cookie", "request_cookie"), ("Content-Type", "request_content_type"),
       ("Accept", "request_accept"), ("Accept-Language", "request_accept_language"),
       ("Accept-Encoding", "request_accept_encoding"), ("DNT", "request_do_not_track"), ("Connection", "request_connection")]

def to_text(r):
    lines = [f"{r['request_http_method']} {r['request_http_request']} {r['request_http_protocol']}"]
    lines += [f"{h}: {r[c]}" for h, c in HDR if r[c]]
    body = r["request_body"]
    return "\n".join(lines) + ("\n\n" + body if body else "")

df["text"] = df.apply(to_text, axis=1)
df["y"] = (~normal).astype(int)
df["labels"] = L.apply(lambda row: [c for c in labels if row[c] == 1 and c != "000 - Normal"], axis=1)
df["ts"] = pd.to_datetime(df["timestamp"], format="%d/%b/%Y:%H:%M:%S %z", errors="coerce", utc=True)
rep["ts_unparsed"] = int(df["ts"].isna().sum())
df["day"] = df["ts"].dt.strftime("%Y-%m-%d")
rep["day_by_class"] = pd.crosstab(df["day"], df["y"]).to_dict()
lens = df["text"].str.len()
rep["text_chars"] = {"mean": float(lens.mean()), "p50": float(lens.median()), "p95": float(lens.quantile(0.95)), "max": int(lens.max())}

# identical request text with conflicting attack/normal labels -> drop; then exact duplicates of (text, labels) -> keep first
nlab = df.groupby("text")["y"].transform("nunique")
rep["conflicting_rows_dropped"] = int((nlab > 1).sum())
df = df[nlab == 1]
before = df["y"].value_counts().to_dict()
df = df.drop_duplicates(subset="text", keep="first").reset_index(drop=True)
rep["dedup"] = {"before": before, "after": df["y"].value_counts().to_dict()}

rng = np.random.default_rng(0)
# random split: stratified 70/10/20 on the deduplicated set
df["split_random"] = ""
for k in (0, 1):
    idx = rng.permutation(df.index[df.y == k].to_numpy())
    a, b = int(0.7 * len(idx)), int(0.8 * len(idx))
    df.loc[idx[:a], "split_random"] = "train"; df.loc[idx[a:b], "split_random"] = "val"; df.loc[idx[b:], "split_random"] = "test"
# time split: attacks occur only on 17-19 Jul 2020, so train/val = 17-18 Jul (90/10), test = 19 Jul.
# Normal requests from later days (20 Jul onwards, never seen in training) form a benign pool for FPR.
days = sorted(d for d in df["day"].dropna().unique())
rep["days"] = days
df["split_time"] = ""
early = df["day"].isin(["2020-07-17", "2020-07-18"])
e_idx = rng.permutation(df.index[early].to_numpy())
n = int(0.9 * len(e_idx))
df.loc[e_idx[:n], "split_time"] = "train"; df.loc[e_idx[n:], "split_time"] = "val"
df.loc[df["day"] == "2020-07-19", "split_time"] = "test"
df.loc[(df["day"] > "2020-07-19") & (df.y == 0), "split_time"] = "benign_pool"
for s in ("split_random", "split_time"):
    rep[s] = pd.crosstab(df[s], df["y"]).to_dict()
# CAPEC labels among attacks in the cleaned set
rep["attack_label_counts_clean"] = pd.Series([l for ls in df.loc[df.y == 1, "labels"] for l in ls]).value_counts().to_dict()

df[["text", "y", "labels", "day", "split_random", "split_time"]].to_parquet(out / "requests.parquet", index=False)
(out / "srbh_report.json").write_text(json.dumps(rep, indent=2, default=str))
print(json.dumps(rep, indent=1, default=str))

try:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{snapshot_download('convaiinnovations/laya', local_files_only=True)}/tokenizer")
    s = df.sample(5000, random_state=0)["text"]
    n = np.array([len(tok(t)["input_ids"]) for t in s])
    print("tokens: mean %.0f p50 %.0f p95 %.0f p99 %.0f max %d; share > 512: %.4f" %
          (n.mean(), np.median(n), np.percentile(n, 95), np.percentile(n, 99), n.max(), (n > 512).mean()))
except Exception as e:
    print("token count skipped:", e)
