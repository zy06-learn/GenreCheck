"""Read-only summary of a source-tracing v4 run (pilot or validation).

Usage (project root, server): python3 scripts/analyze_v4.py RUN_DIR [--gold]
--gold: score against ScreenEval human relevant utterances (utterance level: a unit counts as its line).
"""
from collections import Counter, defaultdict
import json
import sqlite3
import statistics
import sys

run = sys.argv[1]
gold_mode = "--gold" in sys.argv
db = sqlite3.connect(f"file:{run}/run.sqlite?mode=ro", uri=True)
plan = sqlite3.connect(f"file:{run}/plan.sqlite?mode=ro", uri=True)
units_of, items = {}, {}
for sid, src, payload in plan.execute("SELECT sample_id, source_id, item_json FROM items"):
    items[sid] = (src, json.loads(payload))
for src, payload in plan.execute("SELECT source_id, units_json FROM sources"):
    units_of[src] = {u["id"]: u for u in json.loads(payload)}

out = {"run": run}
status, relations, facts, absent = defaultdict(Counter), defaultdict(Counter), defaultdict(list), defaultdict(list)
density, blocks, position, diffuse, malformed = defaultdict(list), defaultdict(Counter), defaultdict(list), Counter(), 0
gold = Counter()
for sid, payload in db.execute("SELECT sample_id, result FROM annotations WHERE sample_id NOT LIKE 'd7/%'"):
    row = json.loads(payload)
    key = f"{row['genre']}|{row['binary_label']}"
    status[key][row["status"]] += 1
    facts[key].append(row["n_facts"])
    if row["n_facts"]:
        absent[key].append(row["n_absent"] / row["n_facts"])
    for f in row["facts"]:
        for g in f["groups"]:
            relations[f"label{row['binary_label']}"][g["relation"]] += 1
    malformed += row["malformed_groups"]
    diffuse[key] += row["diffuse"]
    if row["source_set"]:
        units = units_of[items[sid][0]]
        density[key].append(row["source_tokens"] / max(1, row["document_tokens"]))
        blocks[key][min(row["blocks"], 3)] += 1
        n = max(u["order"] for u in units.values()) or 1
        position[key].append(min(units[i]["order"] for i in row["source_set"]) / n)
    if gold_mode:
        units = units_of[items[sid][0]]
        votes = {int(k): v for k, v in items[sid][1]["gold_votes"].items()}
        union, major = set(votes), {k for k, v in votes.items() if v >= 2}
        traced = {units[m["id"]]["paragraph"] for f in row["facts"] for g in f["groups"] for m in g["members"]}
        chosen = {units[i]["paragraph"] for i in row["source_set"]}
        candidates = {units[i]["paragraph"] for i in row["candidate_ids"]}
        lab = row["binary_label"]
        gold.update({f"l{lab}_n": 1, f"l{lab}_gold": len(union), f"l{lab}_gold_major": len(major),
                     f"l{lab}_traced": len(traced), f"l{lab}_traced_hit": len(traced & union),
                     f"l{lab}_gold_recalled_by_traced": len(union & traced),
                     f"l{lab}_major_recalled_by_traced": len(major & traced),
                     f"l{lab}_chosen": len(chosen), f"l{lab}_chosen_hit": len(chosen & union),
                     f"l{lab}_gold_in_candidates": len(union & candidates),
                     f"l{lab}_any_hit": int(bool(traced & union))})

med = lambda xs: round(statistics.median(xs), 4) if xs else None
out["status_by_genre_label"] = {k: dict(v) for k, v in sorted(status.items())}
out["mean_facts"] = {k: round(statistics.mean(v), 2) for k, v in sorted(facts.items())}
out["mean_absent_fact_share"] = {k: round(statistics.mean(v), 3) for k, v in sorted(absent.items())}
out["relations"] = {k: dict(v) for k, v in sorted(relations.items())}
out["S1_density_median"] = {k: med(v) for k, v in sorted(density.items())}
out["S2_blocks_1_2_3plus"] = {k: dict(sorted(v.items())) for k, v in sorted(blocks.items())}
out["first_source_relative_position_median"] = {k: med(v) for k, v in sorted(position.items())}
out["diffuse_targets"] = dict(diffuse)
out["malformed_groups"] = malformed
if gold_mode:
    for lab in (0, 1):
        g = lambda k: gold[f"l{lab}_{k}"]
        if not g("n"):
            continue
        out[f"gold_label{lab}"] = {
            "targets": g("n"), "targets_with_any_hit": g("any_hit"),
            "recall_union_by_all_traced": round(g("gold_recalled_by_traced") / g("gold"), 3),
            "recall_majority_by_all_traced": round(g("major_recalled_by_traced") / max(1, g("gold_major")), 3),
            "precision_all_traced": round(g("traced_hit") / max(1, g("traced")), 3),
            "precision_source_set": round(g("chosen_hit") / max(1, g("chosen")), 3),
            "candidate_recall_union": round(g("gold_in_candidates") / g("gold"), 3),
        }
d7 = None
try:
    d7 = json.load(open(f"{run}/d7.report.json"))
except FileNotFoundError:
    pass
if d7:
    out["d7"] = {"passed": d7["passed"], "total": d7["total"],
                 "failed": [(c["sample_id"], c["expected"]["expected_ids"], c["source_set"], c["status"])
                            for c in d7["controls"] if not c["passed"]]}
cost = db.execute("SELECT COUNT(*), SUM(charged) FROM requests").fetchone()
out["requests"], out["cost_usd"] = cost[0], round(cost[1] or 0, 4)
targets = len(items)
out["cost_per_target"] = round((cost[1] or 0) / max(1, targets), 6)
out["projected_full_82096_usd"] = round(out["cost_per_target"] * 82096, 2)
print(json.dumps(out, indent=1))
