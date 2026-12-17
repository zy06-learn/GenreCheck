"""Human validation sample for the source tracing and the I2 target judgment (2026-12-13). CPU, read-only, no API.

10 targets per genre (80), drawn with a fixed seed from the analysis set among targets the main tracing traced or
partly traced; the first 3 per genre (24) are marked for a second annotator. For each target: question/topic, target
sentence, source units (id, document, text), and the main run's facts, source set and I2 target label (kept in a
separate key file so the annotator does not see them unless the page shows the tracing for the precision check).

Usage (project root): python3 scripts/human_kit_build_20261213.py results/human_kit_20261213
"""
import json, random, sqlite3, sys
from collections import defaultdict
from pathlib import Path
import csv

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)
DATA = Path("data/benchmark_v2/natural_20261116.jsonl")
TR = Path("results/source_tracing_v51_20261116_full")
I2 = Path("results/rq2_i2_context_v2_full_20261209/i2_context.csv")
PER, OVER = 10, 3
plan, run = sqlite3.connect(TR / "plan.sqlite"), sqlite3.connect(TR / "run.sqlite")
src_of = dict(plan.execute("select sample_id, source_id from items"))
non = {json.loads(l)["sample_id"] for l in open(TR / "noncheckable_targets.jsonl")}
ann = {s: json.loads(r) for s, r in run.execute("select sample_id, result from annotations")}
i2 = {r["id"]: r for r in csv.DictReader(open(I2))}
by_genre = defaultdict(list)
rows = {}
for line in open(DATA, encoding="utf-8"):
    x = json.loads(line)
    a = ann.get(x["id"])
    if x["id"] in non or a is None or a.get("status") not in ("traced", "partly_traced") or x["id"] not in src_of:
        continue
    by_genre[x["genre"]].append(x["id"]); rows[x["id"]] = x
rnd = random.Random(20261213)
items, key = [], {}
for g in sorted(by_genre):
    pick = rnd.sample(sorted(by_genre[g]), PER)
    for k, sid in enumerate(pick):
        x, a = rows[sid], ann[sid]
        units = json.loads(plan.execute("select units_json from sources where source_id=?", (src_of[sid],)).fetchone()[0])
        uid = {u["id"]: f"U{n}" for n, u in enumerate(units)}
        items.append({"item": f"{g}-{k:02d}", "genre": g, "double": k < OVER, "query": x.get("query"),
                      "target": x["summary"],
                      "units": [{"u": uid[u["id"]], "doc": u.get("doc"), "text": u["text"]} for u in units],
                      "tracing_units": [uid[i] for i in a.get("source_set", []) if i in uid]})
        key[f"{g}-{k:02d}"] = {"id": sid, "faithful": int(bool(x["faithful"])), "status": a.get("status"),
                               "n_facts": a.get("n_facts"),
                               "facts": [f.get("text") or f.get("fact") for f in a.get("facts", []) if isinstance(f, dict)],
                               "source_set": [uid[i] for i in a.get("source_set", []) if i in uid],
                               "n_units": len(units), "unit_tokens": sum(u["tokens"] for u in units),
                               "unit_tokens_by_u": {uid[u["id"]]: u["tokens"] for u in units},
                               "I2_tgt": i2.get(sid, {}).get("I2_tgt")}
(OUT / "items.json").write_text(json.dumps(items, ensure_ascii=False))
(OUT / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
print(json.dumps({"items": len(items), "double": sum(i["double"] for i in items),
                  "units_total": sum(len(i["units"]) for i in items)}))
