"""I2 context dependence: agreement of the original pilot (Sonnet 5.5) with a rerun by the same model and with Claude
Opus 5.5 on the same pilot sample (2026-12-13).

Target side: I2_tgt (does the target need earlier sentences of the output), Cohen's kappa and agreement.
Source side: I2_src_share (share of source-set passages needing context), Spearman over targets, and the mean per
genre in each run.

Usage (project root): python3 scripts/i2_agreement_20261213.py OUT_JSON
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(sys.argv[1]); assert not OUT.exists()
RUNS = {"orig": "results/rq2_i2_context_v2_pilot_20261209", "retest": "results/rq2_i2_sonnet_retest_20261213",
        "opus": "results/rq2_i2_opus_20261213"}
GENRES = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
D = {k: pd.read_csv(Path(v) / "i2_context.csv").set_index("id") for k, v in RUNS.items()}


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean(); pe = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


res = {}
for other in ("retest", "opus"):
    o, x = D["orig"], D[other]
    t = o.join(x, rsuffix="_x", how="inner")
    tt = t[(t.I2_tgt_status == "ok") & (t.I2_tgt_status_x == "ok")]
    ss = t[t.I2_src_share.notna() & t.I2_src_share_x.notna()]
    r = {"tgt_n": len(tt), "tgt_agree": float((tt.I2_tgt == tt.I2_tgt_x).mean()), "tgt_kappa": kappa(tt.I2_tgt, tt.I2_tgt_x),
         "tgt_rate": [float(tt.I2_tgt.mean()), float(tt.I2_tgt_x.mean())],
         "src_n": len(ss), "src_spearman": float(ss.I2_src_share.rank().corr(ss.I2_src_share_x.rank())),
         "src_mean": [float(ss.I2_src_share.mean()), float(ss.I2_src_share_x.mean())], "by_genre": {}}
    for g in GENRES:
        a, b = tt[tt.genre == g], ss[ss.genre == g]
        r["by_genre"][g] = {"tgt_rate": [float(a.I2_tgt.mean()), float(a.I2_tgt_x.mean())] if len(a) else None,
                            "src_mean": [float(b.I2_src_share.mean()), float(b.I2_src_share_x.mean())] if len(b) else None}
    gm = pd.DataFrame({g: v["src_mean"] for g, v in r["by_genre"].items() if v["src_mean"]}).T
    r["genre_src_mean_spearman"] = float(gm[0].rank().corr(gm[1].rank()))
    gt = pd.DataFrame({g: v["tgt_rate"] for g, v in r["by_genre"].items() if v["tgt_rate"]}).T
    r["genre_tgt_rate_spearman"] = float(gt[0].rank().corr(gt[1].rank()))
    res[other] = r
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
