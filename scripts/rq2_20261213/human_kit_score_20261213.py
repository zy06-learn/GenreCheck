"""Score the human check of the source tracing (2026-12-13).

Human source set H of an item = units the annotator marked blind (step 2) plus tracing units the annotator confirmed
(step 3). Tracing set T = the main run's source set. Reports, per genre and overall: unit precision |T & H| / |T|,
recall |T & H| / |H| (micro over units and mean over items), Spearman of the evidence share (L1) computed from H and
from T, and agreement of the I2 target judgment. With two annotators: unit-level Cohen's kappa over all units of the
double items (blind marks), Jaccard of the two H sets, and kappa of the I2 judgment.

Usage: python3 human_kit_score_20261213.py KEY.json ANSWERS_A.json [ANSWERS_B.json]
"""
import json, sys
from collections import defaultdict
import numpy as np


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean(); cats = set(a) | set(b)
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1]) if len(x) > 2 else float("nan")


key = json.load(open(sys.argv[1]))
A = json.load(open(sys.argv[2]))["answers"]


def hset(a):
    return set(a["marked"]) | {u for u, v in a.get("check", {}).items() if v == "yes"}


res = defaultdict(lambda: {"tp": 0, "t": 0, "h": 0, "p": [], "r": [], "l1h": [], "l1t": [], "ctx_h": [], "ctx_t": []})
for item, a in A.items():
    if not a.get("done") or item not in key:
        continue
    k = key[item]; g = item.rsplit("-", 1)[0]
    H, T = hset(a), set(k["source_set"])
    tok = k["unit_tokens_by_u"]
    for s in (g, "all"):
        r = res[s]
        r["tp"] += len(H & T); r["t"] += len(T); r["h"] += len(H)
        if T: r["p"].append(len(H & T) / len(T))
        if H: r["r"].append(len(H & T) / len(H))
        if H and T:
            r["l1h"].append(sum(tok[u] for u in H) / k["unit_tokens"]); r["l1t"].append(sum(tok[u] for u in T) / k["unit_tokens"])
        if a.get("context") in ("yes", "no") and k.get("I2_tgt") not in (None, ""):
            r["ctx_h"].append(int(a["context"] == "no")); r["ctx_t"].append(int(float(k["I2_tgt"]) > 0))
out = {}
for s, r in res.items():
    out[s] = {"items": len(r["p"]), "micro_precision": r["tp"] / r["t"] if r["t"] else None,
              "micro_recall": r["tp"] / r["h"] if r["h"] else None,
              "mean_precision": float(np.mean(r["p"])) if r["p"] else None,
              "mean_recall": float(np.mean(r["r"])) if r["r"] else None,
              "l1_spearman": spearman(r["l1h"], r["l1t"]) if len(r["l1h"]) > 2 else None,
              "i2_agree": float(np.mean(np.array(r["ctx_h"]) == np.array(r["ctx_t"]))) if r["ctx_h"] else None,
              "i2_kappa": kappa(r["ctx_h"], r["ctx_t"]) if len(r["ctx_h"]) > 1 else None}
if len(sys.argv) > 3:
    Bn = json.load(open(sys.argv[3]))["answers"]
    ua, ub, ja, ca, cb = [], [], [], [], []
    for item, b in Bn.items():
        a = A.get(item)
        if not a or not a.get("done") or not b.get("done") or item not in key:
            continue
        for n in range(key[item]["n_units"]):
            u = f"U{n}"; ua.append(int(u in a["marked"])); ub.append(int(u in b["marked"]))
        Ha, Hb = hset(a), hset(b)
        ja.append(len(Ha & Hb) / len(Ha | Hb) if Ha | Hb else 1.0)
        if a.get("context") in ("yes", "no") and b.get("context") in ("yes", "no"):
            ca.append(a["context"]); cb.append(b["context"])
    out["inter_annotator"] = {"items": len(ja), "unit_kappa": kappa(ua, ub), "mean_jaccard": float(np.mean(ja)) if ja else None,
                              "i2_kappa": kappa(ca, cb) if len(ca) > 1 else None}
print(json.dumps(out, indent=1))
