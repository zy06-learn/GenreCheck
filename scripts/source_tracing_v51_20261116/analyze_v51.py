"""Read-only summary of a source-tracing v5.1 run; with --gold REFERENCES.jsonl, ScreenEval scoring.

ScreenEval gold: `rel_utt` lists the transcript lines that annotators marked relevant (with repeats when
several annotators chose a line). A unit counts as its line (`turn`). Reported per target, then averaged:
- any_hit: at least one human line among the source set S(t);
- precision_S: share of S(t) lines that humans marked; recall_S_union / recall_S_majority (lines chosen by
  at least two annotators);
- recall_all_union / precision_all: the same for every unit listed in the find-all and omission steps;
- omission_gain: share of human lines recovered only by the omission step.
Usage: python3 analyze_v5.py RUN_DIR [--gold data_r2/external_references.jsonl]
"""
from collections import Counter, defaultdict
import json
import sqlite3
import statistics
import sys

run = sys.argv[1]
gold_path = sys.argv[sys.argv.index("--gold") + 1] if "--gold" in sys.argv else None
db = sqlite3.connect(f"file:{run}/run.sqlite?mode=ro", uri=True)
plan = sqlite3.connect(f"file:{run}/plan.sqlite?mode=ro", uri=True)
source_of = dict(plan.execute("SELECT sample_id, source_id FROM items"))
units_of = {s: {u["id"]: u for u in json.loads(p)} for s, p in plan.execute("SELECT source_id, units_json FROM sources")}
gold = {}
if gold_path:
    for line in open(gold_path, encoding="utf-8"):
        r = json.loads(line)
        gold[r["sample_id"]] = Counter(r["rel_utt"])

mean = lambda xs: round(statistics.mean(xs), 3) if xs else None
med = lambda xs: round(statistics.median(xs), 4) if xs else None
out = {"run": run}
status, fact_status, relations, coverage = defaultdict(Counter), Counter(), Counter(), Counter()
blocks, density, facts, omission_units, redundant, malformed = defaultdict(Counter), defaultdict(list), [], 0, 0, 0
relocated, one_place = 0, defaultdict(Counter)
scores = defaultdict(list)
for sid, payload in db.execute("SELECT sample_id, result FROM annotations WHERE sample_id NOT LIKE 'd7/%'"):
    r = json.loads(payload)
    key = f"{r['setting']['task']}|{'+'.join(r['setting']['source_forms'])}|{r['binary_label']}"
    status[key][r["status"]] += 1
    facts.append(r["n_facts"])
    malformed += r["malformed"]
    omission_units += r["n_found_by_omission"]
    redundant += r["redundant_facts"]
    relocated += r.get("relocated", 0)
    for f in r["facts"]:
        fact_status[f["status"]] += 1
        for x in f["units"]:
            relations[x["relation"]] += 1
            coverage[x["coverage"]] += 1
    if r["source_set"]:
        blocks[key][min(r["blocks"], 3)] += 1
        one_place[key][min(r.get("blocks_one_place_per_fact", r["blocks"]), 3)] += 1
        density[key].append(r["source_tokens"] / max(1, r["document_tokens"]))
    if sid in gold and gold[sid]:
        units = units_of[source_of[sid]]
        line = lambda uid: units[uid]["turn"]
        human, major = set(gold[sid]), {k for k, v in gold[sid].items() if v >= 2}
        chosen = {line(uid) for uid in r["source_set"]}
        listed = {line(x["id"]) for f in r["facts"] for x in f["units"]}
        by_find = {line(x["id"]) for f in r["facts"] for x in f["units"] if x["found_by"] == "find"}
        scores["any_hit"].append(float(bool(chosen & human)))
        scores["precision_S"].append(len(chosen & human) / len(chosen) if chosen else 0.0)
        scores["recall_S_union"].append(len(chosen & human) / len(human))
        if major:
            scores["recall_S_majority"].append(len(chosen & major) / len(major))
            scores["recall_all_majority"].append(len(listed & major) / len(major))
        scores["recall_all_union"].append(len(listed & human) / len(human))
        scores["precision_all"].append(len(listed & human) / len(listed) if listed else 0.0)
        scores["omission_gain"].append(len((listed - by_find) & human) / len(human))
        scores["S_lines"].append(len(chosen))
        scores["human_lines"].append(len(human))

out["status_by_setting_label"] = {k: dict(v) for k, v in sorted(status.items())}
out["fact_status"] = dict(fact_status)
out["mean_facts"] = mean(facts)
out["unit_relations"], out["unit_coverage"] = dict(relations), dict(coverage)
out["units_found_by_omission"], out["redundant_facts"] = omission_units, redundant
out["S1_density_median"] = {k: med(v) for k, v in sorted(density.items())}
out["S2_blocks_1_2_3plus"] = {k: dict(sorted(v.items())) for k, v in sorted(blocks.items())}
out["S2_one_place_per_fact_1_2_3plus"] = {k: dict(sorted(v.items())) for k, v in sorted(one_place.items())}
out["malformed"], out["relocated"] = malformed, relocated
if scores:
    out["screeneval"] = {"targets": len(scores["any_hit"]), **{k: mean(v) for k, v in scores.items()}}
try:
    d7 = json.load(open(f"{run}/d7.report.json"))
    out["d7"] = {"passed": d7["passed"], "total": d7["total"],
                 "failed": [(c["sample_id"], c["expected"]["expected_ids"], c["source_set"], c["status"],
                             c["expected"]["expected_status"]) for c in d7["controls"] if not c["passed"]]}
except FileNotFoundError:
    pass
n, cost = db.execute("SELECT COUNT(*), COALESCE(SUM(charged), 0) FROM requests").fetchone()
targets = len(source_of)
out.update(requests=n, cost_usd=round(cost, 4), cost_per_target=round(cost / max(1, targets), 5))
print(json.dumps(out, indent=1))
