"""Re-score saved Laya SR-BH predictions with signature-flagged Normal rows removed from val/test/pool.
Usage: python srbh_rescore.py PREP_DIR ckpt/srbh_*/eval_lo.npz   (writes eval_clean.json next to each)
Row order is rebuilt exactly as laya_ft.py build_srbh wrote the JSONL files.
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from laya_ft import binary_metrics

prep = Path(sys.argv[1])
df = pd.read_parquet(prep / "requests.parquet")
df["suspect"] = pd.read_parquet(prep / "flags.parquet")["suspect_normal"].to_numpy()
for f in sys.argv[2:]:
    split = "time" if "srbh_time" in f else "random"
    z = np.load(f)
    keep, lo, y = {}, {}, {}
    for part in ("val", "test", "benign_pool"):
        if f"{part}_attack" not in z:
            continue
        d = df[df[f"split_{split}"] == part]
        if part == "benign_pool":
            d = d.sample(min(len(d), 100_000), random_state=0)
        assert len(d) == len(z[f"{part}_y"]) and (d["y"].to_numpy() == z[f"{part}_y"]).all(), (f, part)
        k = ~d["suspect"].to_numpy()
        lo[part] = (z[f"{part}_attack"][:, 1] - z[f"{part}_attack"][:, 0])[k]
        y[part] = z[f"{part}_y"][k]
        keep[part] = {"kept": int(k.sum()), "dropped": int((~k).sum())}
    r = binary_metrics(lo["val"], y["val"], lo["test"], y["test"], lo.get("benign_pool"))
    out = Path(f).with_name("eval_clean.json")
    out.write_text(json.dumps({"t1": r, "rows": keep}, indent=2))
    print(Path(f).parent.name, keep, {k: round(v, 4) for k, v in r.items()})
