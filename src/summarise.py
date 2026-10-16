"""Aggregate results JSONL files into mean/std tables. Usage: python summarise.py results/*.jsonl"""
import sys
import pandas as pd

df = pd.concat([pd.read_json(p, lines=True) for p in sys.argv[1:]], ignore_index=True)
keys = ["split", "task", "ablate_shortcuts", "model"]
pd.set_option("display.width", 250, "display.max_columns", 30)
for task, cols in (("t1", ["auroc", "auprc", "tpr@0.01", "tpr@0.001", "pool_fpr@0.001", "ece", "lat_ms_p50", "throughput_per_s"]),
                   ("t3", ["auroc", "auprc", "tpr@0.01", "tpr@0.001", "pool_fpr@0.001", "ece"]),
                   ("t2", ["macro_f1", "acc"])):
    d = df[df.task == task]
    cols = [c for c in cols if c in d]
    g = d.groupby(keys)[cols]
    t = g.mean().round(4).astype(str) + " ± " + g.std().fillna(0).round(4).astype(str)
    print(f"\n### {task}\n", t.to_string())
