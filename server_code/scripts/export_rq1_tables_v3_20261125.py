"""v3 (2026-11-25): adds the Claude Sonnet confidence run (0-100 probability). Flat tables for the RQ1 analysis from every finished verifier run (read-only on all inputs).

A run counts as finished when its meta.json says every item was written. Scores of finished runs are joined to the
core-set metadata; timed batches give latency. Run directories are searched in RUN_DIRS order and the first
finished run of a config is used. Re-running writes a new OUT_DIR (never overwrites).

Outputs (OUT_DIR, default results/rq1_natural_20261125_conf):
  targets.csv  one row per target: metadata, non-checkable flag, one score column per finished verifier
  batches.csv  one row per timed batch: config, genre|length level, attempted, succeeded, seconds
  verifiers.json  config -> run directory, n_items, n_failed, binary flag

Run on the server from the project root:  python3 scripts/export_rq1_tables_v2_20261124.py [OUT_DIR]
"""
import csv, json, sys
from pathlib import Path

DATA = Path("data/benchmark_v2/natural_20261116.jsonl")
NONCHECK = Path("results/source_tracing_v51_20261116_full/noncheckable_targets.jsonl")
RUN_DIRS = [Path("results/natural_round1_20261116"), Path("results/natural_round2_20261122"),
            Path("results/natural_llm_20261123"), Path("results/natural_sonnet_20261123"),
            Path("results/natural_sonnet_conf_20261125")]
EXCLUDE = {"llm-qwen3.5-0.8b-direct", "llm-qwen3.5-2b-direct"}  # direct prompt with question/topic, superseded
BINARY = {"judge-claude-sonnet-5.5-whole"}  # yes/no output: score is 0 or 1
META = ["id", "dataset", "genre", "task", "generator", "source_cluster_id"]
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/rq1_natural_20261125_conf")

OUT.mkdir(parents=True, exist_ok=True)
for name in ("targets.csv", "batches.csv", "verifiers.json"):
    if (OUT / name).exists():
        sys.exit(f"refusing to overwrite {OUT / name}")

runs = {}
for base in RUN_DIRS:
    for meta in sorted(base.glob("*/natural_20261116/meta.json")):
        cfg = meta.parts[-3]
        m = json.loads(meta.read_text())
        if cfg in runs or cfg in EXCLUDE or not m.get("n_items") or m.get("n_written") != m["n_items"]:
            continue
        runs[cfg] = {"dir": str(meta.parent), "n_items": m["n_items"], "n_failed": m.get("n_failed"),
                     "binary": cfg in BINARY}

rows = {}
with open(DATA, encoding="utf-8") as f:
    for line in f:
        x = json.loads(line)
        r = {k: x.get(k) for k in META}
        r["src_tokens"] = x["ref_tokens"]["sources"]
        r["src_bin"] = x["level"].split("|", 1)[1]
        r["faithful"] = int(bool(x["faithful"]))
        rows[x["id"]] = r
nonchk = {json.loads(l)["sample_id"] for l in open(NONCHECK)}
for sid, r in rows.items():
    r["noncheckable"] = int(sid in nonchk)

for cfg, info in runs.items():
    with open(Path(info["dir"]) / "scores.jsonl", encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            if x["id"] in rows:
                rows[x["id"]][cfg] = "" if x["score"] is None else x["score"]

cols = META + ["src_tokens", "src_bin", "faithful", "noncheckable"] + list(runs)
with open(OUT / "targets.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows.values())

with open(OUT / "batches.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["config", "level", "attempted", "succeeded", "elapsed_s", "valid"])
    for cfg, info in runs.items():
        for line in open(Path(info["dir"]) / "cost.jsonl", encoding="utf-8"):
            b = json.loads(line)
            w.writerow([cfg, b["metadata"]["src_bin"], b["attempted_count"], b["succeeded_count"],
                        b["batch_elapsed_s"], b["measurement_valid"]])
(OUT / "verifiers.json").write_text(json.dumps(runs, indent=1))
print(len(rows), "targets;", len(runs), "finished verifiers ->", OUT)
