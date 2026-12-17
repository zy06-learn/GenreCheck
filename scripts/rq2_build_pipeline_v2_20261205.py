"""RQ2 controlled items, pipeline v2 (2026-12-05): every LLM step uses a published prompt (rq2_llm_steps_v2).

E1  NoLiMa-style chunked scan of the filler with Claude Haiku 5.5 and Claude Sonnet 5.5 (Qwen dropped 2026-12-05); a filler document with any chunk
    flagged by either model is excluded and E1 is rebuilt; only the base items whose filler changed are scanned
    again; up to MAX_ROUNDS; base items still flagged afterwards are dropped with all their variants.
E2  decontextualized moves: plan the rewrite jobs (places and control dummies of the 2026-12-04 E2 build), rewrite
    with Haiku (SAFE prompt), program check (every number and the speaker label kept), bidirectional entailment
    (Farquhar et al. prompt) and the stand-alone test (Choi et al.) with both models; a rewrite is accepted only if
    it passes everything; then build the conditions.
Inputs from the 2026-12-04 run under ROOT (e1_r1, e2_build) are reused, nothing there is changed.
Usage (project root, ANTHROPIC_API_KEY set, PYTHONPATH=src): python3 scripts/rq2_build_pipeline_v2_20261205.py ROOT
"""
import json, re, subprocess, sys
from collections import Counter
from pathlib import Path

ROOT = Path(sys.argv[1])
PY, STEPS = "envs/main/bin/python", "scripts/rq2_llm_steps_v2_20261205.py"
N_PER_GENRE, N_POS, MAX_ROUNDS, BACKENDS = 150, 50, 3, ["haiku", "sonnet"]  # 2026-12-05 (user): API checkers only
summary_path = ROOT / "summary_v2.json"
summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}


def sh(*args):
    print(">>", " ".join(map(str, args)), flush=True)
    subprocess.run([str(a) for a in args], check=True)


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def dump(rows, p):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def save():
    summary_path.write_text(json.dumps(summary, indent=1))


# ------------------------------------------------------------------------------------------------ E2 (shorter, first)
E2D = ROOT / "v2_e2d"
if not (E2D / "rewrite_jobs.jsonl").exists():
    sh(PY, "scripts/rq2_build_e2d_20261205.py", "plan", ROOT / "e2_build/e2_items.jsonl", E2D)
if not (E2D / "rewrites_haiku.jsonl").exists() or not (E2D / "summary_e2rewrite_haiku.json").exists():
    sh(PY, STEPS, "e2rewrite", E2D / "rewrite_jobs.jsonl", E2D, "haiku")
rw = load(E2D / "rewrites_haiku.jsonl")
label = re.compile(r"^\s*([^:\n]{1,40}):")
nums = lambda s: re.findall(r"\d+(?:[.,]\d+)?", s)
prog_ok = set()
for r in rw:
    if r["rewritten"] is None:
        continue
    m = label.match(r["text"])
    keeps_label = (not m) or r["rewritten"].lstrip().startswith(m.group(0).strip())
    keeps_nums = all(n in r["rewritten"] for n in nums(r["text"]))
    if keeps_label and keeps_nums:
        prog_ok.add(r["job_id"])
for task in ["e2entail", "e2standalone"]:
    for b in BACKENDS:
        if not (E2D / f"summary_{task}_{b}.json").exists():
            sh(PY, STEPS, task, E2D / "rewrites_haiku.jsonl", E2D, b)
passed = {f"{t}_{b}": set(json.loads((E2D / f"pass_{t}_{b}.json").read_text())) for t in ["e2entail", "e2standalone"] for b in BACKENDS}
accepted = {r["job_id"]: r["rewritten"] for r in rw
            if r["job_id"] in prog_ok and all(r["job_id"] in s for s in passed.values())}
(E2D / "accepted_rewrites.json").write_text(json.dumps(accepted, ensure_ascii=False))
if not (E2D / "e2d_items.jsonl").exists():
    sh(PY, "scripts/rq2_build_e2d_20261205.py", "apply", ROOT / "e2_build/e2_items.jsonl", E2D, E2D / "accepted_rewrites.json")
genre = {r["job_id"]: r["genre"] for r in rw}
summary["e2d"] = {"rewrite_jobs": len(rw), "infeasible": sum(r["infeasible"] for r in rw),
                  "unparsed": sum(r["unparsed"] for r in rw), "program_ok": len(prog_ok),
                  "passed": {k: len(v) for k, v in passed.items()}, "accepted": len(accepted),
                  "accepted_by_genre": {g: f"{sum(1 for j in accepted if genre[j] == g)}/{n}"
                                        for g, n in sorted(Counter(genre.values()).items())},
                  "build": json.loads((E2D / "e2d_summary.json").read_text())}
save()
print(json.dumps(summary["e2d"], indent=1), flush=True)

# ------------------------------------------------------------------------------------------------ E1
excl_path = ROOT / "v2_e1_exclude_cumulative.jsonl"
excl, rounds, still_bad = set(), [], set()
builds = {1: ROOT / "e1_r1"}
to_check = builds[1] / "e1_items.jsonl"
for rnd in range(1, MAX_ROUNDS + 1):
    cdir = ROOT / f"v2_check_e1_r{rnd}"
    for b in BACKENDS:
        if not (cdir / f"summary_e1scan_{b}.json").exists():
            sh(PY, STEPS, "e1scan", to_check, cdir, b)
    new = set()
    for b in BACKENDS:
        for l in open(cdir / f"exclude_{b}.jsonl"):
            e = json.loads(l)
            new.add((e["base_id"], e["source_id"], int(e["doc"])))
    flagged = {k[0] for k in new}
    rounds.append({"round": rnd, "scanned_bases": len({json.loads(l)["e1"]["base_id"] for l in open(to_check)}),
                   "flagged_bases": len(flagged), "new_excluded_docs": len(new - excl)})
    print(json.dumps(rounds[-1]), flush=True)
    still_bad = flagged
    if not flagged or rnd == MAX_ROUNDS:
        break
    excl |= new
    dump([{"base_id": a, "source_id": s, "doc": d} for a, s, d in sorted(excl)], excl_path)
    builds[rnd + 1] = ROOT / f"v2_e1_r{rnd + 1}"
    if not (builds[rnd + 1] / "e1_items.jsonl").exists():
        sh(PY, "scripts/rq2_build_e1_20261204.py", builds[rnd + 1], N_PER_GENRE, N_POS, excl_path)
    to_check = builds[rnd + 1] / "e1_items_rescan.jsonl"
    dump([y for y in load(builds[rnd + 1] / "e1_items.jsonl") if y["e1"]["base_id"] in flagged], to_check)

last = max(builds)
e1 = load(builds[last] / "e1_items.jsonl")
dump([y for y in e1 if y["e1"]["base_id"] not in still_bad], ROOT / "v2_e1_final.jsonl")
bases = {y["e1"]["base_id"]: y["genre"] for y in e1}
summary["e1"] = {"rounds": rounds, "build_used": str(builds[last]), "base_items": len(bases),
                 "dropped_bases": len(still_bad), "dropped_bases_by_genre": dict(Counter(bases[b] for b in still_bad if b in bases)),
                 "excluded_filler_docs": len(excl), "variants_kept": sum(1 for y in e1 if y["e1"]["base_id"] not in still_bad)}
save()
print(json.dumps(summary, indent=1))
print("PIPELINE V2 DONE", flush=True)
