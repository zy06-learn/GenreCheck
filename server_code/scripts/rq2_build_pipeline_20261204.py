"""Build the RQ2 controlled items E1 and E2 and run both LLM checks (2026-12-04, approved by the user).

Steps (each writes under ROOT; nothing outside ROOT is changed):
  1. build E1 round 1 (150 base items per genre, 50 per genre in the 4K position subset) and E2 (150 per genre)
  2. E2: check every moved segment with Claude Haiku 5.5 and Qwen3.8-27B; a variant flagged by either is dropped
  3. E1: check the filler of every base item with both models; filler documents flagged by either go to a cumulative
     exclusion list; E1 is rebuilt with the list and only the base items whose filler changed are checked again;
     up to MAX_ROUNDS rounds; base items still flagged after the last round are dropped with all their variants
  4. write final item files and a summary with drop counts by genre
SKIP_E2=1 skips step 2 (2026-12-05: the E2 move check flagged most moved variants, E2 waits for a design decision).
Usage (project root, ANTHROPIC_API_KEY set, PYTHONPATH=src):
  python3 scripts/rq2_build_pipeline_20261204.py ROOT
"""
import json, os, subprocess, sys
from collections import Counter
from pathlib import Path

ROOT = Path(sys.argv[1])
ROOT.mkdir(parents=True, exist_ok=True)
PY = "envs/main/bin/python"
DIM = "results/rq2_dimensions_20261204/dimensions.csv"
N_PER_GENRE, N_POS, MAX_ROUNDS = 150, 50, 3
BACKENDS = ["haiku", "qwen"]


def sh(*args):
    print(">>", " ".join(map(str, args)), flush=True)
    subprocess.run([str(a) for a in args], check=True)


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def dump(rows, p):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def flagged_keys(check_dir, kind, backend):
    return set(json.loads((check_dir / f"summary_{kind}_{backend}.json").read_text())["flagged_keys"])


summary = {}

# 1. builds
e2_dir = ROOT / "e2_build"
if not (e2_dir / "e2_items.jsonl").exists():
    sh(PY, "scripts/rq2_build_e2_20261204.py", DIM, e2_dir, N_PER_GENRE)
e1_dir = {1: ROOT / "e1_r1"}
if not (e1_dir[1] / "e1_items.jsonl").exists():
    sh(PY, "scripts/rq2_build_e1_20261204.py", e1_dir[1], N_PER_GENRE, N_POS)

# 2. E2 checks
e2_check = ROOT / "check_e2"
SKIP_E2 = os.environ.get("SKIP_E2") == "1"
for b in ([] if SKIP_E2 else BACKENDS):
    if not (e2_check / f"summary_e2_{b}.json").exists():
        sh(PY, "scripts/rq2_llm_check_20261204.py", "e2", e2_dir / "e2_items.jsonl", e2_check, b)
bad_variants = set() if SKIP_E2 else None
if not SKIP_E2:
    bad_variants = {k.split("|")[0] for b in BACKENDS for k in flagged_keys(e2_check, "e2", b)}
if not SKIP_E2:
    e2_items = load(e2_dir / "e2_items.jsonl")
    e2_final = [y for y in e2_items if y["id"] not in bad_variants]
    dump(e2_final, ROOT / "e2_final.jsonl")
    drop = Counter((y["genre"], y["e2"]["condition"]) for y in e2_items if y["id"] in bad_variants)
    tot = Counter((y["genre"], y["e2"]["condition"]) for y in e2_items)
    summary["e2"] = {"variants": len(e2_items), "dropped": len(bad_variants), "kept": len(e2_final),
                     "dropped_by_genre_condition": {f"{g}|{c}": f"{drop[(g, c)]}/{n}" for (g, c), n in sorted(tot.items())},
                     "flagged_by": {b: len(flagged_keys(e2_check, "e2", b)) for b in BACKENDS}}
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=1))

# 3. E1 checks with rebuild rounds
excl_path = ROOT / "e1_exclude_cumulative.jsonl"
excl = set()
to_check = e1_dir[1] / "e1_items.jsonl"
still_bad, rounds = set(), []
for rnd in range(1, MAX_ROUNDS + 1):
    cdir = ROOT / f"check_e1_r{rnd}"
    for b in BACKENDS:
        if not (cdir / f"summary_e1_{b}.json").exists():
            sh(PY, "scripts/rq2_llm_check_20261204.py", "e1", to_check, cdir, b)
    new = set()
    for b in BACKENDS:
        for l in open(cdir / f"exclude_{b}.jsonl"):
            e = json.loads(l)
            new.add((e["base_id"], e["source_id"], int(e["doc"])))
    flagged_bases = {k.split("|")[0] for b in BACKENDS for k in flagged_keys(cdir, "e1", b)}
    rounds.append({"round": rnd, "checked_items": len({json.loads(l)["e1"]["base_id"] for l in open(to_check)}),
                   "flagged_bases": len(flagged_bases), "new_excluded_docs": len(new - excl)})
    print(json.dumps(rounds[-1]), flush=True)
    still_bad = flagged_bases
    if not flagged_bases or rnd == MAX_ROUNDS:
        break
    excl |= new
    dump([{"base_id": a, "source_id": s, "doc": d} for a, s, d in sorted(excl)], excl_path)
    e1_dir[rnd + 1] = ROOT / f"e1_r{rnd + 1}"
    if not (e1_dir[rnd + 1] / "e1_items.jsonl").exists():
        sh(PY, "scripts/rq2_build_e1_20261204.py", e1_dir[rnd + 1], N_PER_GENRE, N_POS, excl_path)
    rebuilt = load(e1_dir[rnd + 1] / "e1_items.jsonl")
    to_check = e1_dir[rnd + 1] / "e1_items_recheck.jsonl"
    dump([y for y in rebuilt if y["e1"]["base_id"] in flagged_bases], to_check)

last = max(e1_dir)
e1_items = load(e1_dir[last] / "e1_items.jsonl")
e1_final = [y for y in e1_items if y["e1"]["base_id"] not in still_bad]
dump(e1_final, ROOT / "e1_final.jsonl")
bases = {y["e1"]["base_id"]: y["genre"] for y in e1_items}
summary["e1"] = {"rounds": rounds, "build_used": str(e1_dir[last]), "base_items": len(bases),
                 "dropped_bases": len(still_bad), "variants_kept": len(e1_final),
                 "dropped_bases_by_genre": dict(Counter(bases[b] for b in still_bad if b in bases)),
                 "excluded_filler_docs": len(excl)}
(ROOT / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
print("PIPELINE DONE", flush=True)
