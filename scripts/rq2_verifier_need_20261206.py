"""Verifier inputs for the final RQ2 sets, without repeating work (user decision 2026-12-06: do not run verifiers on
items outside the latest sets, and do not rerun an item a configuration has already scored with the same input).

For one final set and every configuration, writes the items that still need a score: the set's items minus those whose
verifier input (sources + summary) is identical to an item the configuration already scored in an earlier run
(RQ1 natural runs, the first RQ2 controlled runs). Unmodified conditions are therefore taken from RQ1.
Also writes reuse.jsonl: for each skipped item, the earlier run and item id whose score it takes.

Usage (project root): python3 scripts/rq2_verifier_need_20261206.py SET_JSONL OUT_DIR
  writes OUT_DIR/<config>/<SET stem>.jsonl, OUT_DIR/<config>/reuse.jsonl, OUT_DIR/summary.json
"""
import hashlib, json, sys
from collections import Counter
from pathlib import Path

SET, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=False)
CONFIGS = ("lex-rougeL-p factcc-official factcc-chunked hhem-1.0-open alignscore-base alignscore-large minicheck-rbta "
           "minicheck-dbta factcg-official minicheck-ft5 hhem-2.1-open summac-conv-vitc minicheck-bespoke7b "
           "judge-qwen3.5-9b-aggrefact summac-zs-vitc-fullread infuse").split()
# earlier runs: (input file, run roots whose <config>/<input stem>/scores.jsonl may hold scores)
PRIOR = [("data/benchmark_v2/natural_20261116.jsonl",
          ["results/natural_round1_20261116", "results/natural_round2_20261122", "results/natural_llm_20261123"]),
         ("data/benchmark_v2/rq2_e2_20261206.jsonl", ["results/rq2_controlled_runs_20261206"]),
         ("data/benchmark_v2/rq2_e1_20261206.jsonl", ["results/rq2_controlled_runs_20261206"])]
H = lambda y: hashlib.sha1(json.dumps([y["sources"], y["summary"]], ensure_ascii=False).encode("utf-8")).hexdigest()

# content hash of every earlier input item
prior_hash = {}  # (input stem, id) -> hash
for inp, _ in PRIOR:
    stem = Path(inp).stem
    for l in open(inp, encoding="utf-8"):
        y = json.loads(l)
        prior_hash[(stem, y["id"])] = H(y)

items = [json.loads(l) for l in open(SET, encoding="utf-8")]
hashes = [H(y) for y in items]
summ = {"set": str(SET), "items": len(items), "per_config": {}}
for cfg in CONFIGS:
    scored = {}  # hash -> (run dir, id), first earlier score found
    for inp, roots in PRIOR:
        stem = Path(inp).stem
        for root in roots:
            p = Path(root) / cfg / stem / "scores.jsonl"
            if not p.exists():
                continue
            for l in open(p):
                r = json.loads(l)
                h = prior_hash.get((stem, r["id"]))
                if h and h not in scored:
                    scored[h] = (str(p.parent), r["id"])
    d = OUT / cfg
    d.mkdir()
    need, src = 0, Counter()
    with open(d / f"{SET.stem}.jsonl", "w", encoding="utf-8") as f, open(d / "reuse.jsonl", "w") as g:
        for y, h in zip(items, hashes):
            if h in scored:
                g.write(json.dumps({"id": y["id"], "from_run": scored[h][0], "from_id": scored[h][1]}) + "\n")
                src[scored[h][0].split("/")[1]] += 1
            else:
                f.write(json.dumps(y, ensure_ascii=False) + "\n")
                need += 1
    summ["per_config"][cfg] = {"need": need, "reused": dict(src)}
    print(cfg, need, dict(src), flush=True)
(OUT / "summary.json").write_text(json.dumps(summ, indent=1))
