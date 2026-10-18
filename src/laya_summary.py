"""Mean ± std of Laya eval.json files across seeds.
Usage: python laya_summary.py ckpt/*/eval.json
Checkpoint directory names encode the run: {rand|random|time}_cat[_os]_s{seed}.
"""
import json, re, sys
import pandas as pd

rows = []
for p in sys.argv[1:]:
    m = re.search(r"(rand|random|time)_cat(_os)?_s(\d+)", p)
    if not m:
        continue
    r = json.load(open(p))
    rows.append({"split": "time" if m[1] == "time" else "random", "variant": "oversampled" if m[2] else "plain",
                 "seed": int(m[3]), "t1_auroc": r["t1"]["auroc"], "t1_tpr@1%": r["t1"]["tpr@0.01"],
                 "t1_tpr@0.1%": r["t1"]["tpr@0.001"], "t1_pool_fpr@0.1%": r["t1"].get("pool_fpr@0.001"),
                 "t1_ece": r["t1"]["ece"], "t3_auprc": r["t3"]["auprc"], "t3_tpr@1%": r["t3"]["tpr@0.01"],
                 "t2_macro_f1": r["t2"]["macro_f1"], "t2_acc": r["t2"]["acc"], "lat_ms_p50": r["lat_ms_p50_3q"]})
df = pd.DataFrame(rows)
g = df.groupby(["split", "variant"])
cols = [c for c in df.columns if c not in ("split", "variant", "seed")]
out = g[cols].mean().round(4).astype(str) + " ± " + g[cols].std().fillna(0).round(4).astype(str)
out.insert(0, "n_seeds", g.size())
pd.set_option("display.width", 250, "display.max_columns", 20)
print(out.T.to_string())
