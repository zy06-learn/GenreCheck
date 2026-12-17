"""Collect the round-1 natural results into two flat tables for the RQ1 analysis (read-only on all inputs).

Outputs (OUT_DIR, default results/rq1_natural_20261123):
  targets.csv  one row per target: metadata, tracing dimensions (L1 share, L2 places, atomic facts), the
               non-checkable flag, and one score column per round-1 verifier (empty = no score, e.g. HHEM OOM)
  batches.csv  one row per timed batch: config, genre|length bin, attempted/succeeded, seconds, tokens read

Run on the server from the project root:
    python3 scripts/export_rq1_natural_tables_20261123.py
"""
import csv, json, sqlite3, sys
from pathlib import Path

DATA = Path("data/benchmark_v2/natural_20261116.jsonl")
R1 = Path("results/natural_round1_20261116")
TRACE = Path("results/source_tracing_v51_20261116_full")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/rq1_natural_20261123")
CONFIGS = ["summac-zs-vitc-fullread", "alignscore-large", "minicheck-ft5", "factcg-official", "hhem-2.1-open", "infuse"]
META = ["id", "dataset", "subset", "genre", "task", "query_type", "generator", "source_cluster_id"]

OUT.mkdir(parents=True, exist_ok=True)
for p in (OUT / "targets.csv", OUT / "batches.csv"):
    if p.exists():
        sys.exit(f"refusing to overwrite {p}")

rows = {}
with open(DATA, encoding="utf-8") as f:
    for line in f:
        x = json.loads(line)
        r = {k: x.get(k) for k in META}
        r["src_tokens"], r["tgt_tokens"] = x["ref_tokens"]["sources"], x["ref_tokens"]["summary"]
        r["src_bin"] = x["level"].split("|", 1)[1]
        r["faithful"] = int(bool(x["faithful"]))
        rows[x["id"]] = r

nonchk = {json.loads(l)["sample_id"] for l in open(TRACE / "noncheckable_targets.jsonl")}
db = sqlite3.connect(f"file:{TRACE}/run.sqlite?mode=ro", uri=True)
for sid, payload in db.execute("SELECT sample_id, result FROM annotations"):
    if sid not in rows:
        continue
    a = json.loads(payload)
    has_src = bool(a.get("source_set"))
    rows[sid].update(trace_status=a["status"], n_facts=a["n_facts"], n_absent=a["n_absent"],
                     L1_share=round(a["source_tokens"] / max(1, a["document_tokens"]), 6) if has_src else "",
                     L2_places=a["blocks_one_place_per_fact"] if has_src else "",
                     L2_blocks_all=a["blocks"] if has_src else "")
for sid, r in rows.items():
    r["noncheckable"] = int(sid in nonchk)

for c in CONFIGS:
    with open(R1 / c / "natural_20261116/scores.jsonl", encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            if x["id"] in rows:
                rows[x["id"]][c] = "" if x["score"] is None else x["score"]

cols = META + ["src_tokens", "tgt_tokens", "src_bin", "faithful", "trace_status", "n_facts", "n_absent",
               "L1_share", "L2_places", "L2_blocks_all", "noncheckable"] + CONFIGS
with open(OUT / "targets.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows.values():
        w.writerow(r)

with open(OUT / "batches.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["config", "level", "attempted", "succeeded", "elapsed_s", "input_tokens", "output_tokens", "valid"])
    for c in CONFIGS:
        for line in open(R1 / c / "natural_20261116/cost.jsonl", encoding="utf-8"):
            b = json.loads(line)
            k = b.get("counters") or {}
            w.writerow([c, b["metadata"]["src_bin"], b["attempted_count"], b["succeeded_count"], b["batch_elapsed_s"],
                        k.get("model_input_tokens"), k.get("model_output_tokens"), b["measurement_valid"]])
print(len(rows), "targets ->", OUT)
