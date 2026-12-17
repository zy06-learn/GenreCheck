"""Read-only comparison of two v3 pilot runs on the same targets, plus v1 (supported-label confirmation),
per-model verdicts, and cross-model agreement (Cohen's kappa on the raw verdicts of shared groups).

Usage (project root, server): python3 scripts/compare_v3_pilots.py OLD_RUN NEW_RUN
"""
import json, sqlite3, sys
from collections import Counter

V1 = "results/evidence_annotation_full_20261114_v1/run.sqlite"


def load(run):
    db = sqlite3.connect(f"file:{run}/run.sqlite?mode=ro", uri=True)
    return {sid: json.loads(r) for sid, r in db.execute("SELECT sample_id, result FROM annotations")}


def kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


old, new = load(sys.argv[1]), load(sys.argv[2])
v1db = sqlite3.connect(f"file:{V1}?mode=ro", uri=True)
v1 = {sid: json.loads(r)["reference_status"] for sid, r in v1db.execute("SELECT sample_id, result FROM annotations")}

shared = sorted(k for k in set(old) & set(new) if new[k].get("control") is None)
out = {"shared_targets": len(shared)}
for label in (0, 1):
    ids = [k for k in shared if new[k]["binary_label"] == label]
    out[f"label{label}_n"] = len(ids)
    out[f"label{label}_status_old"] = dict(Counter(old[k]["reference_status"] for k in ids))
    out[f"label{label}_status_new"] = dict(Counter(new[k]["reference_status"] for k in ids))
sup = [k for k in shared if new[k]["binary_label"] == 0 and k in v1]
out["label0_with_v1_n"] = len(sup)
out["label0_rate_v1_confirmed"] = round(sum(v1[k] == "confirmed" for k in sup) / len(sup), 3)
out["label0_rate_old_supported"] = round(sum(old[k]["reference_status"] == "supported" for k in sup) / len(sup), 3)
out["label0_rate_new_supported"] = round(sum(new[k]["reference_status"] == "supported" for k in sup) / len(sup), 3)
out["label0_old_vs_new"] = {f"old={a}|new={b}": n for (a, b), n in Counter(
    (old[k]["reference_status"] == "supported", new[k]["reference_status"] == "supported") for k in sup).items()}
for name, runs in (("old", old), ("new", new)):
    raw, pairs, groups = Counter(), [], Counter()
    for k in shared:
        for c in runs[k]["reviewed"]:
            d = c.get("verdict_details", {})
            for m, x in d.items():
                raw[(m, x["raw"])] += 1
            if len(d) == 2:
                a, b = [d[m]["raw"] for m in sorted(d)]
                pairs.append((a, b))
            groups[c["status"]] += 1
    out[f"{name}_raw_verdicts"] = {f"{m}|{v}": n for (m, v), n in sorted(raw.items())}
    out[f"{name}_cross_model_kappa"] = kappa(pairs)
    out[f"{name}_cross_model_agreement"] = round(sum(a == b for a, b in pairs) / len(pairs), 3) if pairs else None
    out[f"{name}_group_status"] = dict(groups)
    out[f"{name}_mean_set_units"] = round(
        sum(len(runs[k]["primary_set"]["members"]) for k in shared if runs[k]["primary_set"])
        / max(1, sum(1 for k in shared if runs[k]["primary_set"])), 2)
print(json.dumps(out, indent=1))
