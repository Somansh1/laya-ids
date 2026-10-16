"""Classical baselines on the prepared splits.
Usage: python baselines.py PREP_DIR SPLIT(random|time) OUT_JSONL
Runs tasks t1 (attack vs benign), t2 (10-class), t3 (DoS vs rest), with and without shortcut features.
"""
import sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, FunctionTransformer
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, recall_score, accuracy_score
import xgboost as xgb

prep, split, out_path = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
SHORTCUTS = ["FWD Init Win Bytes", "Bwd Init Win Bytes", "Fwd Seg Size Min"]
SEEDS = [0, 1, 2, 3, 4]
DOS = 3

df = pd.read_parquet(prep / "flows.parquet")
FEATS = json.loads((prep / "features.json").read_text())
col = f"split_{split}"
parts = {s: df[df[col] == s] for s in ("train", "val", "test")}
pool = df[df[col] == "benign_pool"]

def target(task, y):
    return {"t1": (y > 0).astype(int), "t2": y, "t3": (y == DOS).astype(int)}[task]

slog = FunctionTransformer(lambda x: np.sign(x) * np.log1p(np.abs(x)))

def serialise(X):
    cols = X.columns
    return ["; ".join(f"{c.replace(' ', '_')}={v:.4g}" for c, v in zip(cols, row)) for row in X.to_numpy()]

def models(task, seed):
    multi = task == "t2"
    return {
        "logreg": make_pipeline(slog, StandardScaler(), LogisticRegression(max_iter=2000, n_jobs=-1)),
        "rf": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed),
        "xgb": xgb.XGBClassifier(n_estimators=600, max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=-1,
                                 random_state=seed, objective="multi:softprob" if multi else "binary:logistic",
                                 early_stopping_rounds=30),
        "mlp": make_pipeline(slog, StandardScaler(), MLPClassifier((256, 128), early_stopping=True, max_iter=200, random_state=seed)),
        "tfidf": make_pipeline(FunctionTransformer(serialise), TfidfVectorizer(token_pattern=r"[^; ]+", min_df=2),
                               LogisticRegression(max_iter=2000, solver="saga")),
    }

def ece(y, p, bins=10):
    e = np.linspace(0, 1, bins + 1); tot = 0.0
    for lo, hi in zip(e[:-1], e[1:]):
        m = (p > lo) & (p <= hi)
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)

def binary_metrics(m, Xv, yv, Xt, yt, Xp):
    pv, pt = m.predict_proba(Xv)[:, 1], m.predict_proba(Xt)[:, 1]
    r = {"auroc": roc_auc_score(yt, pt), "auprc": average_precision_score(yt, pt), "ece": ece(yt, pt)}
    neg_v = np.sort(pv[yv == 0])
    pp = m.predict_proba(Xp)[:, 1] if Xp is not None else None
    for f in (0.01, 0.001):
        thr = neg_v[min(len(neg_v) - 1, int(np.ceil((1 - f) * len(neg_v))))]  # threshold chosen on validation
        r[f"tpr@{f}"] = float((pt[yt == 1] > thr).mean())
        r[f"test_fpr@{f}"] = float((pt[yt == 0] > thr).mean())
        if pp is not None:
            r[f"pool_fpr@{f}"] = float((pp > thr).mean())
    return {k: float(v) for k, v in r.items()}

def multi_metrics(m, Xt, yt):
    pred = m.predict(Xt)
    rec = recall_score(yt, pred, average=None, labels=range(10), zero_division=0)
    return {"macro_f1": float(f1_score(yt, pred, average="macro")), "acc": float(accuracy_score(yt, pred)),
            "recall_per_class": [float(x) for x in rec]}

def latency(m, X):
    one = X.iloc[[0]]
    for _ in range(5): m.predict_proba(one)
    ts = []
    for i in range(200):
        t = time.perf_counter(); m.predict_proba(X.iloc[[i]]); ts.append(time.perf_counter() - t)
    big = X.iloc[:10000]
    t = time.perf_counter(); m.predict_proba(big); thr = len(big) / (time.perf_counter() - t)
    return {"lat_ms_p50": 1000 * float(np.median(ts)), "lat_ms_p95": 1000 * float(np.percentile(ts, 95)), "throughput_per_s": float(thr)}

with out_path.open("a") as fo:
    for ablate in (False, True):
        feats = [c for c in FEATS if not (ablate and c in SHORTCUTS)]
        Xtr, Xv, Xt = (parts[s][feats] for s in ("train", "val", "test"))
        Xp = pool[feats] if pool is not None else None
        for task in ("t1", "t3", "t2"):
            ytr, yv, yt = (target(task, parts[s]["y"]).to_numpy() for s in ("train", "val", "test"))
            for name in ("logreg", "tfidf", "xgb", "rf", "mlp"):
                for seed in (SEEDS if name in ("xgb", "rf", "mlp") else [0]):
                    m = models(task, seed)[name]
                    t0 = time.time()
                    if name == "xgb":
                        m.fit(Xtr, ytr, eval_set=[(Xv, yv)], verbose=False)
                    else:
                        m.fit(Xtr, ytr)
                    rec = {"split": split, "task": task, "ablate_shortcuts": ablate, "model": name, "seed": seed,
                           "fit_s": round(time.time() - t0, 1)}
                    if task == "t2":
                        rec.update(multi_metrics(m, Xt, yt))
                    else:
                        rec.update(binary_metrics(m, Xv, yv, Xt, yt, Xp if name != "tfidf" else None))
                    if seed == 0:
                        rec.update(latency(m, Xt))
                    fo.write(json.dumps(rec) + "\n"); fo.flush()
                    print(rec, flush=True)
