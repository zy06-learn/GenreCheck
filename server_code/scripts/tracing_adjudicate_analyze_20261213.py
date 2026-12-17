"""Summarise the third-reader adjudication (2026-12-13).

Per target, the yes rate of each unit group (listed by both runs / only the main run A / only the second run B) is
taken from the adjudicated units (a sample when capped) and scaled to the group's full size. This gives, per
target, an estimated number of relevant units, and from it the precision and recall of each run. Means over
targets, by genre, with bootstrap intervals over targets.

Usage (project root): python3 scripts/tracing_adjudicate_analyze_20261213.py RUN_A RUN_B ADJ_DIR OUT_JSON
"""
import json, sqlite3, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

A_DIR, B_DIR, ADJ, OUT = map(Path, sys.argv[1:5])
assert not OUT.exists()
rng = np.random.default_rng(20261213)


def ann(run):
    con = sqlite3.connect(run / "run.sqlite")
    return {s: json.loads(r) for s, r in con.execute("select sample_id, result from annotations")}


A, B = ann(A_DIR), ann(B_DIR)
rows = [json.loads(l) for l in open(ADJ / "answers.jsonl")]
by = defaultdict(lambda: defaultdict(list))
for r in rows:
    g = "both" if r["in_a"] and r["in_b"] else ("a" if r["in_a"] else "b")
    by[r["sample_id"]][g].append(r["answer"])
unparsed = sum(r["answer"] is None for r in rows)
def grp(r):
    return "both" if r["in_a"] and r["in_b"] else ("a" if r["in_a"] else "b")


group_rate = {g: float(np.mean([r["answer"] == "yes" for r in rows if r["answer"] is not None and grp(r) == g]))
              for g in ("both", "a", "b")}

per = []
for sid, gs in by.items():
    a, b = set(A[sid]["source_set"]), set(B[sid]["source_set"])
    n = {"both": len(a & b), "a": len(a - b), "b": len(b - a)}
    rate = {}
    for g in n:
        ans = [x for x in gs.get(g, []) if x is not None]
        rate[g] = np.mean([x == "yes" for x in ans]) if ans else group_rate[g]  # fallback: pooled rate of the group
    rel = {g: n[g] * rate[g] for g in n}
    tot = sum(rel.values())
    if tot == 0:
        continue
    per.append({"id": sid, "genre": A[sid].get("genre"), "rel": tot,
                "p_a": (rel["both"] + rel["a"]) / len(a), "r_a": (rel["both"] + rel["a"]) / tot,
                "p_b": (rel["both"] + rel["b"]) / len(b), "r_b": (rel["both"] + rel["b"]) / tot,
                "n_a": len(a), "n_b": len(b)})


def summ(sub):
    out = {"targets": len(sub)}
    for k in ("p_a", "r_a", "p_b", "r_b", "rel", "n_a", "n_b"):
        v = np.array([x[k] for x in sub])
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)]
        out[k] = [round(float(v.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
    return out


res = {"units_adjudicated": len(rows), "unparsed": unparsed, "spend": json.load(open(ADJ / "spend.json")),
       "yes_rate_by_group": group_rate,
       "units_by_group": {g: sum(grp(r) == g for r in rows) for g in ("both", "a", "b")},
       "all": summ(per)}
genres = sorted({x["genre"] for x in per if x["genre"]})
res["by_genre"] = {g: summ([x for x in per if x["genre"] == g]) for g in genres} if len(genres) > 1 else {}
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
