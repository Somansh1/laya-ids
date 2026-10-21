"""Text baselines for SR-BH 2020 attack-vs-normal (T1).
Usage: python srbh_baselines.py PREP_DIR SPLIT(random|time) OUT_JSONL [CLEAN]
CLEAN: "" (published labels), "eval" (drop signature-flagged Normal rows from val/test/pool),
       "all" (also drop them from train). Flags come from srbh_flag.py.
"""
import sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score
import xgboost as xgb

prep, split, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
df = pd.read_parquet(prep / "requests.parquet")
clean = sys.argv[4] if len(sys.argv) > 4 else ""
if clean:
    suspect = pd.read_parquet(prep / "flags.parquet")["suspect_normal"].to_numpy()
    sc = df[f"split_{split}"]
    drop = suspect & (sc.isin(["val", "test", "benign_pool"]) | ((sc == "train") & (clean == "all")))
    df = df[~drop]
P = {s: df[df[f"split_{split}"] == s] for s in ("train", "val", "test", "benign_pool")}

def ece(y, p, bins=10):
    e = np.linspace(0, 1, bins + 1)
    return float(sum(((p > lo) & (p <= hi)).mean() * abs(y[(p > lo) & (p <= hi)].mean() - p[(p > lo) & (p <= hi)].mean())
                     for lo, hi in zip(e[:-1], e[1:]) if ((p > lo) & (p <= hi)).any()))

def score_fn(m):
    return (lambda X: m.predict_proba(X)[:, 1]) if hasattr(m, "predict_proba") else m.decision_function

models = {
    "tfidf_char_lr": lambda s: make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=500_000,
                                                             sublinear_tf=True, dtype=np.float32), LogisticRegression(C=10, max_iter=3000)),
    "tfidf_word_lr": lambda s: make_pipeline(TfidfVectorizer(token_pattern=r"[A-Za-z0-9_%.\-]+", min_df=2, max_features=500_000,
                                                             sublinear_tf=True, dtype=np.float32), LogisticRegression(C=10, max_iter=3000)),
    "tfidf_char_svm": lambda s: make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=500_000,
                                                              sublinear_tf=True, dtype=np.float32), LinearSVC(C=1.0)),
    "tfidf_char_xgb": lambda s: make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=50_000,
                                                              sublinear_tf=True, dtype=np.float32),
                                              xgb.XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.1, subsample=0.8,
                                                                colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=s)),
}

with out.open("a") as fo:
    for name, mk in models.items():
        for seed in ([0, 1, 2] if name == "tfidf_char_xgb" else [0]):
            m = mk(seed)
            t0 = time.time()
            m.fit(P["train"]["text"], P["train"]["y"])
            f = score_fn(m)
            pv, pt, pp = f(P["val"]["text"]), f(P["test"]["text"]), None
            yv, yt = P["val"]["y"].to_numpy(), P["test"]["y"].to_numpy()
            r = {"dataset": "srbh", "split": split, "clean": clean, "model": name, "seed": seed, "fit_s": round(time.time() - t0, 1),
                 "auroc": roc_auc_score(yt, pt), "auprc": average_precision_score(yt, pt)}
            if hasattr(m, "predict_proba"):
                r["ece"] = ece(yt, pt)
            neg = np.sort(pv[yv == 0])
            for fpr in (0.01, 0.001):
                thr = neg[min(len(neg) - 1, int(np.ceil((1 - fpr) * len(neg))))]
                r[f"tpr@{fpr}"] = float((pt[yt == 1] > thr).mean()); r[f"test_fpr@{fpr}"] = float((pt[yt == 0] > thr).mean())
                if len(P["benign_pool"]):
                    if pp is None:
                        pp = f(P["benign_pool"]["text"])
                    r[f"pool_fpr@{fpr}"] = float((pp > thr).mean())
            if seed == 0:
                X = P["test"]["text"]
                for i in range(10): f(X.iloc[[i]])
                lat = []
                for i in range(300):
                    t = time.perf_counter(); f(X.iloc[[i]]); lat.append(time.perf_counter() - t)
                t = time.perf_counter(); f(X.iloc[:20000]); thr_s = 20000 / (time.perf_counter() - t)
                r.update(lat_ms_p50=1000 * float(np.median(lat)), lat_ms_p95=1000 * float(np.percentile(lat, 95)), throughput_per_s=thr_s)
            r = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in r.items()}
            fo.write(json.dumps(r) + "\n"); fo.flush(); print(r, flush=True)
