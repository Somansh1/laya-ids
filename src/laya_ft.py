"""Fine-tune and evaluate Laya on CIC-UNSW-NB15 flows.

  python laya_ft.py build PREP_DIR SPLIT OUT_DIR [--k K]          # write train/val/test/pool JSONL
  python laya_ft.py train DATA_DIR CKPT_OUT [--frac F] [--epochs E] [--seed S] [--max-len L]
  python laya_ft.py eval  DATA_DIR CKPT [--pool-n N] [--out OUT_JSON]   # CKPT may be "base"

One state (a serialised flow) carries three questions: attack (noul), dos (noul), category (choice).
"""
import argparse, json, os, random, time
from pathlib import Path
import numpy as np

CLASSES = ["Benign", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode", "Worms"]
DEFS = {
    "Benign": "normal traffic",
    "Analysis": "port scans, spam and HTML file penetration",
    "Backdoor": "bypassing authentication to gain covert remote access",
    "DoS": "making a server or network resource unavailable",
    "Exploits": "exploiting a known software vulnerability",
    "Fuzzers": "sending random data to crash a program or network",
    "Generic": "attacks against block ciphers using collisions",
    "Reconnaissance": "probing and gathering information",
    "Shellcode": "a small code payload used to exploit a vulnerability",
    "Worms": "code that copies itself to spread to other computers",
}
QUESTIONS = {
    "attack": {"type": "noul", "instructions": "Is this network flow part of an attack?"},
    "dos": {"type": "noul", "instructions": "Is this network flow part of a denial-of-service attack?"},
    "category": {"type": "choice", "instructions": "Which category does this network flow belong to?", "criteria": DEFS},
}
QIDS = list(QUESTIONS)


def base_dir():
    from huggingface_hub import snapshot_download
    return snapshot_download("convaiinnovations/laya", local_files_only=True)


# ------------------------------------------------------------------ build
def build(a):
    import pandas as pd
    prep, out = Path(a.prep), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    feats = json.loads((prep / "features.json").read_text())
    imp = json.loads(Path(a.importance).read_text())["xgb_importance_order"]
    order = [c for c in imp if c in feats] + [c for c in feats if c not in imp]
    cols = order[: a.k] if a.k else order
    df = pd.read_parquet(prep / "flows.parquet", columns=cols + ["y", f"split_{a.split}"])
    sc = f"split_{a.split}"
    qs = a.questions.split(",")
    for part in ("train", "val", "test", "benign_pool"):
        d = df[df[sc] == part]
        if part == "benign_pool":
            d = d.sample(min(len(d), a.pool_n), random_state=0)
        X, y = d[cols].to_numpy(), d["y"].to_numpy()
        with open(out / f"{part}.jsonl", "w") as f:
            for row, lab in zip(X, y):
                state = "; ".join(f"{c}={v:.4g}" for c, v in zip(cols, row))
                exp = {"attack": bool(lab > 0), "dos": bool(lab == 3), "category": CLASSES[lab]}
                f.write(json.dumps({"state": state, "questions": {q: QUESTIONS[q] for q in qs},
                                    "expected": {q: exp[q] for q in qs}, "y": int(lab)}) + "\n")
        print(part, len(d), flush=True)
    (out / "meta.json").write_text(json.dumps({"split": a.split, "features": cols, "questions": qs}))


def build_srbh(a):
    import pandas as pd
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(Path(a.prep) / "requests.parquet")
    if a.drop_suspect:
        # drop signature-flagged Normal rows from every split (srbh_flag.py)
        df = df[~pd.read_parquet(Path(a.prep) / "flags.parquet")["suspect_normal"].to_numpy()]
    q = {"attack": {"type": "noul", "instructions": "Is this HTTP request an attack on the web server?"}}
    for part in ("train", "val", "test", "benign_pool"):
        d = df[df[f"split_{a.split}"] == part]
        if not len(d):
            continue
        if part == "benign_pool":
            d = d.sample(min(len(d), 100_000), random_state=0)
        with open(out / f"{part}.jsonl", "w") as f:
            for t, y in zip(d["text"], d["y"]):
                f.write(json.dumps({"state": t, "questions": q, "expected": {"attack": bool(y)}, "y": int(y)}) + "\n")
        print(part, len(d), flush=True)


# ------------------------------------------------------------------ train
def train(a):
    from laya.train import TrainConfig, finetune
    if a.bf16:
        # Laya autocasts to fp16, which overflowed to NaN on some SR-BH runs; bf16 keeps fp32's range at fp16 speed
        import torch, laya.train as lt
        def _forward_bf16(model, batch, device, amp, detach_encoder):
            args = (batch["input_ids"].to(device), batch["attention_mask"].to(device),
                    batch["marker_pos"].to(device), batch["marker_mask"].to(device), batch["qtype"].to(device))
            kwargs = {"detach_encoder": detach_encoder}
            if "option_ids" in batch:
                kwargs.update(position_ids=batch["position_ids"].to(device), option_ids=batch["option_ids"].to(device))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits, _act = model(*args, **kwargs)
            return logits.float()
        lt._forward = _forward_bf16
    src = Path(a.data) / "train.jsonl"
    if a.frac < 1.0 or a.oversample:
        lines = src.read_text().splitlines()
        rng = random.Random(a.seed)
        rng.shuffle(lines)
        lines = lines[: int(len(lines) * a.frac)]
        if a.oversample:
            # upsample rare classes (with replacement) to min(N, 20x their count)
            # ponytail: duplicates can land in Laya's calibration slice; switch to a loss weight if temperatures look off
            by = {}
            for ln in lines:
                by.setdefault(json.loads(ln)["y"], []).append(ln)
            for y, ls in by.items():
                target = min(a.oversample, 20 * len(ls))
                if y != 0 and len(ls) < target:
                    lines += rng.choices(ls, k=target - len(ls))
            rng.shuffle(lines)
            print("oversampled class counts:", {y: min(a.oversample, 20 * len(ls)) if y and len(ls) < a.oversample else len(ls) for y, ls in sorted(by.items())})
        src = Path(a.out + "_subset.jsonl")
        src.write_text("\n".join(lines) + "\n")
    cfg = TrainConfig(epochs=a.epochs, micro_batch=a.micro_batch, grad_accum=a.grad_accum, seed=a.seed,
                      max_len=a.max_len, loss=a.loss, amp=False if a.no_amp else None, shuffle_options=("choice",), log_every=200)
    t0 = time.time()
    summary = finetune(str(src), base_dir(), a.out, cfg, device="cuda")
    summary["wall_s"] = time.time() - t0
    Path(a.out, "train_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=1, default=str)[:4000])


# ------------------------------------------------------------------ eval
def score(model, tok, cfg, rows, device, max_len, head_max_len, bs=256):
    """Temperature-scaled logits per question: dict qid -> (n, k) array (softmax gives calibrated probabilities)."""
    import torch
    from laya.train import items_from_rows, encode_item, _forward
    from laya.common import collate_items
    temps = cfg.get("temperature", [1.0, 1.0, 1.0])
    qids = list(rows[0]["questions"])
    out = {q: [] for q in qids}
    for start in range(0, len(rows), bs // len(qids)):
        chunk = rows[start:start + bs // len(qids)]
        items, skipped = items_from_rows(tok, chunk, max_len, head_max_len)
        assert not skipped and len(items) == len(chunk) * len(qids), skipped
        batch = collate_items([[encode_item(tok, it, max_len, head_max_len) for it in items]], tok.pad_token_id)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = _forward(model, batch, device, amp=False, detach_encoder=False)
        logits = logits.float().cpu().numpy()
        for i, it in enumerate(items):
            # keep logits, not probabilities: near-certain softmax outputs round to exactly 1.0 and tie at the threshold
            out[qids[i % len(qids)]].append(logits[i, : it["k"]] / temps[it["qtype"]])
    return {q: np.stack(v) for q, v in out.items()}


def logsumexp(z, axis=1):
    m = z.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def binary_metrics(sv, yv, st, yt, sp):
    """Scores are log-odds of the positive class; thresholds are chosen on validation negatives."""
    pv, pt, pp = sv, st, sp
    prob = 1 / (1 + np.exp(-np.clip(st, -50, 50)))
    from sklearn.metrics import roc_auc_score, average_precision_score
    e = np.linspace(0, 1, 11)
    ece = sum(((prob > lo) & (prob <= hi)).mean() * abs(yt[(prob > lo) & (prob <= hi)].mean() - prob[(prob > lo) & (prob <= hi)].mean())
              for lo, hi in zip(e[:-1], e[1:]) if ((prob > lo) & (prob <= hi)).any())
    r = {"auroc": roc_auc_score(yt, pt), "auprc": average_precision_score(yt, pt), "ece": ece}
    neg = np.sort(pv[yv == 0])
    for f in (0.01, 0.001):
        thr = neg[min(len(neg) - 1, int(np.ceil((1 - f) * len(neg))))]
        r[f"tpr@{f}"] = (pt[yt == 1] > thr).mean()
        r[f"test_fpr@{f}"] = (pt[yt == 0] > thr).mean()
        if pp is not None:
            r[f"pool_fpr@{f}"] = (pp > thr).mean()
    return {k: float(v) for k, v in r.items()}


def evaluate(a):
    import torch
    from laya.train import load_checkpoint, read_jsonl
    from sklearn.metrics import f1_score, accuracy_score, recall_score, confusion_matrix
    dev = torch.device("cuda")
    ckpt = base_dir() if a.ckpt == "base" else a.ckpt
    model, tok, cfg = load_checkpoint(ckpt)
    model.to(dev).eval()
    max_len, hml = a.max_len or cfg.get("max_len", 512), cfg.get("head_max_len", 192)
    d = Path(a.data)
    parts = {p: read_jsonl(str(d / f"{p}.jsonl")) for p in ("val", "test", "benign_pool") if (d / f"{p}.jsonl").exists()}
    if a.pool_n and "benign_pool" in parts:
        parts["benign_pool"] = parts["benign_pool"][: a.pool_n]
    P, Y, T = {}, {}, {}
    for p, rows in parts.items():
        t0 = time.time()
        P[p] = score(model, tok, cfg, rows, dev, max_len, hml)
        T[p] = len(rows) / (time.time() - t0)
        Y[p] = np.array([r["y"] for r in rows])
        print(p, len(rows), f"{T[p]:.0f} flows/s (3 questions each)", flush=True)
    has_cat = "category" in P["test"]
    # log-odds per binary task
    for dq in P.values():
        if "attack" in dq:
            dq["attack_lo"] = dq["attack"][:, 1] - dq["attack"][:, 0]
        else:
            z = dq["category"]
            dq["attack_lo"] = logsumexp(z[:, 1:]) - z[:, 0]
        if "category" in dq:
            z = dq["category"]
            dq["dos_lo"] = z[:, 3] - logsumexp(np.delete(z, 3, axis=1))
    res = {"ckpt": a.ckpt, "max_len": max_len, "throughput_flows_per_s": T["test"]}
    pool = P.get("benign_pool")
    res["t1"] = binary_metrics(P["val"]["attack_lo"], (Y["val"] > 0).astype(int), P["test"]["attack_lo"],
                               (Y["test"] > 0).astype(int), pool["attack_lo"] if pool else None)
    if has_cat:
      res["t3"] = binary_metrics(P["val"]["dos_lo"], (Y["val"] == 3).astype(int), P["test"]["dos_lo"],
                               (Y["test"] == 3).astype(int), pool["dos_lo"] if pool else None)
    if has_cat:
      pred = P["test"]["category"].argmax(1)
      res["t2"] = {"macro_f1": float(f1_score(Y["test"], pred, average="macro")), "acc": float(accuracy_score(Y["test"], pred)),
                 "recall_per_class": recall_score(Y["test"], pred, average=None, labels=range(10), zero_division=0).tolist(),
                 "confusion": confusion_matrix(Y["test"], pred, labels=range(10)).tolist()}
    # single-flow latency: one state, all three questions, batch of 3 items
    rows = parts["test"][:200]
    for r in rows[:10]:
        score(model, tok, cfg, [r], dev, max_len, hml)
    lat = []
    for r in rows:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        score(model, tok, cfg, [r], dev, max_len, hml)
        torch.cuda.synchronize(); lat.append(time.perf_counter() - t0)
    res["lat_ms_p50_3q"], res["lat_ms_p95_3q"] = 1000 * float(np.median(lat)), 1000 * float(np.percentile(lat, 95))
    out = a.out or str(Path(ckpt if a.ckpt != "base" else a.data) / "eval.json")
    Path(out).write_text(json.dumps(res, indent=2))
    np.savez_compressed(Path(out).with_suffix(".npz"), **{f"{p}_{q}": v for p, dq in P.items() for q, v in dq.items()},
                        **{f"{p}_y": y for p, y in Y.items()})
    print(json.dumps({k: v for k, v in res.items() if k != "t2"}, indent=1), "t2", res.get("t2", {}).get("macro_f1"))


def bench(a):
    """Latency/throughput on one GPU (and CPU for batch 1) for Laya checkpoints, plus XGBoost on CPU."""
    import torch, subprocess
    import pandas as pd
    import xgboost as xgb
    from laya.train import load_checkpoint, read_jsonl
    res = {"gpu_state_before": subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
                                              "--format=csv,noheader"], capture_output=True, text=True).stdout}
    for spec in a.ckpts:
        name, ckpt, data = spec.split(":")
        rows = read_jsonl(str(Path(data) / "test.jsonl"))[:4000]
        model, tok, cfg = load_checkpoint(ckpt)
        ml, hml = cfg.get("max_len", 512), cfg.get("head_max_len", 192)
        r = {}
        for dev_name in ("cuda", "cpu"):
            dev = torch.device(dev_name)
            model.to(dev).eval()
            n1 = 500 if dev_name == "cuda" else 50
            for x in rows[:10]:
                score(model, tok, cfg, [x], dev, ml, hml)
            lat = []
            for x in rows[:n1]:
                if dev_name == "cuda": torch.cuda.synchronize()
                t0 = time.perf_counter(); score(model, tok, cfg, [x], dev, ml, hml)
                if dev_name == "cuda": torch.cuda.synchronize()
                lat.append(time.perf_counter() - t0)
            r[f"{dev_name}_bs1_p50_ms"] = 1000 * float(np.median(lat))
            r[f"{dev_name}_bs1_p95_ms"] = 1000 * float(np.percentile(lat, 95))
            if dev_name == "cuda":
                for bs in (8, 32, 128, 256):
                    t0 = time.perf_counter(); score(model, tok, cfg, rows, dev, ml, hml, bs=bs)
                    torch.cuda.synchronize()
                    r[f"cuda_bs{bs}_flows_per_s"] = len(rows) / (time.perf_counter() - t0)
        r["mean_tokens"] = float(np.mean([len(tok(x["state"])["input_ids"]) for x in rows[:1000]]))
        res[name] = r
        print(name, r, flush=True)
        del model; torch.cuda.empty_cache()
    # XGBoost on CPU: native booster, single row and batch
    df = pd.read_parquet(Path(a.prep) / "flows.parquet")
    feats = json.loads((Path(a.prep) / "features.json").read_text())
    tr, va, te = (df[df.split_random == s] for s in ("train", "val", "test"))
    m = xgb.XGBClassifier(n_estimators=600, max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                          tree_method="hist", n_jobs=16, early_stopping_rounds=30)
    m.fit(tr[feats], (tr.y > 0).astype(int), eval_set=[(va[feats], (va.y > 0).astype(int))], verbose=False)
    b, X = m.get_booster(), te[feats].to_numpy(np.float32)
    for nthread in (1, 16):
        b.set_param({"nthread": nthread})
        for i in range(20): b.inplace_predict(X[i:i + 1])
        lat = []
        for i in range(2000):
            t0 = time.perf_counter(); b.inplace_predict(X[i:i + 1]); lat.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); b.inplace_predict(X); thr = len(X) / (time.perf_counter() - t0)
        res[f"xgb_cpu_{nthread}thr"] = {"bs1_p50_ms": 1000 * float(np.median(lat)), "bs1_p95_ms": 1000 * float(np.percentile(lat, 95)),
                                        "batch_flows_per_s": thr, "trees": int(b.num_boosted_rounds())}
        print("xgb", nthread, res[f"xgb_cpu_{nthread}thr"], flush=True)
    res["gpu_state_after"] = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
                                             "--format=csv,noheader"], capture_output=True, text=True).stdout
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("prep"); b.add_argument("split"); b.add_argument("out")
    b.add_argument("--k", type=int, default=0); b.add_argument("--importance", default="results/explore_report.json")
    b.add_argument("--pool-n", type=int, default=200_000)
    b.add_argument("--questions", default="attack,dos,category")
    t = sub.add_parser("train"); t.add_argument("data"); t.add_argument("out")
    t.add_argument("--frac", type=float, default=1.0); t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--seed", type=int, default=0); t.add_argument("--max-len", type=int, default=768)
    t.add_argument("--micro-batch", type=int, default=32); t.add_argument("--grad-accum", type=int, default=2)
    t.add_argument("--loss", default="rlcd")
    t.add_argument("--oversample", type=int, default=0)
    t.add_argument("--no-amp", action="store_true", help="train in fp32 (slower; avoids fp16 overflow)")
    t.add_argument("--bf16", action="store_true", help="autocast to bf16 instead of Laya's fp16")
    e = sub.add_parser("eval"); e.add_argument("data"); e.add_argument("ckpt")
    e.add_argument("--pool-n", type=int, default=0); e.add_argument("--max-len", type=int, default=0)
    e.add_argument("--out", default="")
    bs_ = sub.add_parser("build_srbh"); bs_.add_argument("prep"); bs_.add_argument("split"); bs_.add_argument("out"); bs_.add_argument("--drop-suspect", action="store_true")
    bn = sub.add_parser("bench"); bn.add_argument("out"); bn.add_argument("--prep", default="prep")
    bn.add_argument("--ckpts", nargs="+", required=True, help="name:ckpt_dir:data_dir")
    a = ap.parse_args()
    {"build": build, "build_srbh": build_srbh, "train": train, "eval": evaluate, "bench": bench}[a.cmd](a)
