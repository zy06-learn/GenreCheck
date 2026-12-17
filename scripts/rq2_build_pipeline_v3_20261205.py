"""RQ2 controlled items, pipeline v3 (2026-12-05, user decision): program first, then ONE check by Claude Sonnet 5.5,
then Sonnet fixes only the items that failed; no second check after the fix. Prompts as in v2 (published ones).

E2  the program-built moves of the 2026-12-04 E2 build are kept. Every moved passage (places, and the control
    dummies) is checked with the stand-alone test of Choi et al. (TACL 2021) on its ORIGINAL text. A passage that
    fails is rewritten by Sonnet with the SAFE prompt (NeurIPS 2024); a rewrite must keep every number and the
    speaker label (program check). The texts used for a base item (original where stand-alone, rewritten where
    not) are the same in every condition of that item, so the rewrite is held constant across conditions:
    orig (natural text), d_orig (final texts in place = baseline), d_gathered, d_spread, d_control. A base item
    loses its moved conditions only if a needed passage is INFEASIBLE or fails the program check.
E1  (only with RUN_E1=1) the filler of every base item is scanned once by Sonnet with the NoLiMa prompt
    (1,000-character chunks, 800 stride); filler documents with a flagged chunk are replaced by rebuilding E1
    with them excluded; no rescan.
Inputs reused from ROOT (e1_r1, e2_build, v2_e2d/rewrite_jobs.jsonl); outputs under ROOT/v3_*.
Usage (project root, ANTHROPIC_API_KEY set): [RUN_E1=1] python3 scripts/rq2_build_pipeline_v3_20261205.py ROOT
"""
import json, os, re, subprocess, sys
from collections import Counter
from pathlib import Path

ROOT = Path(sys.argv[1])
PY, STEPS = "envs/main/bin/python", "scripts/rq2_llm_steps_v2_20261205.py"
N_PER_GENRE, N_POS = 150, 50
summary_path = ROOT / "summary_v3.json"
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


# ------------------------------------------------------------------------------------------------ E2
E2 = ROOT / "v3_e2"
E2.mkdir(parents=True, exist_ok=True)
jobs_path = ROOT / "v2_e2d/rewrite_jobs.jsonl"  # every moved passage with its preceding context (program, v2 plan)
jobs = load(jobs_path)
if not (E2 / "summary_e2standalone_orig_sonnet.json").exists():
    sh(PY, STEPS, "e2standalone_orig", jobs_path, E2, "sonnet")
alone = set(json.loads((E2 / "pass_e2standalone_orig_sonnet.json").read_text()))
fail_path = E2 / "rewrite_jobs_failed.jsonl"
dump([j for j in jobs if j["job_id"] not in alone], fail_path)
if not (E2 / "summary_e2rewrite_sonnet.json").exists():
    sh(PY, STEPS, "e2rewrite", fail_path, E2, "sonnet")
rw = {r["job_id"]: r for r in load(E2 / "rewrites_sonnet.jsonl")}
label = re.compile(r"^\s*([^:\n]{1,40}):")
nums = lambda s: re.findall(r"\d+(?:[.,]\d+)?", s)
final, why = {}, Counter()
for j in jobs:
    jid = j["job_id"]
    if jid in alone:
        final[jid] = j["text"]; why["stand_alone_as_is"] += 1
        continue
    r = rw.get(jid)
    if not r or r["rewritten"] is None:
        why["infeasible_or_unparsed"] += 1
        continue
    m = label.match(j["text"])
    if (m and not r["rewritten"].lstrip().startswith(m.group(0).strip())) or not all(n in r["rewritten"] for n in nums(j["text"])):
        why["rewrite_failed_program_check"] += 1
        continue
    final[jid] = r["rewritten"]; why["rewritten"] += 1
(E2 / "final_texts.json").write_text(json.dumps(final, ensure_ascii=False))
if not (E2 / "e2d_items.jsonl").exists():
    sh(PY, "scripts/rq2_build_e2d_20261205.py", "apply", ROOT / "e2_build/e2_items.jsonl", E2, E2 / "final_texts.json")
by_genre = Counter((j["genre"], j["job_id"] in final) for j in jobs)
summary["e2"] = {"passages": len(jobs), "outcome": dict(why),
                 "usable_by_genre": {g: f"{by_genre[(g, True)]}/{by_genre[(g, True)] + by_genre[(g, False)]}"
                                     for g in sorted({j['genre'] for j in jobs})},
                 "build": json.loads((E2 / "e2d_summary.json").read_text())}
save()
print(json.dumps(summary["e2"], indent=1), flush=True)

# ------------------------------------------------------------------------------------------------ E1
if os.environ.get("RUN_E1") == "1":
    C1 = ROOT / "v3_check_e1"
    if not (C1 / "summary_e1scan_sonnet.json").exists():
        sh(PY, STEPS, "e1scan", ROOT / "e1_r1/e1_items.jsonl", C1, "sonnet")
    excl = C1 / "exclude_sonnet.jsonl"
    flagged = {json.loads(l)["base_id"] for l in open(excl)}
    B = ROOT / "v3_e1"
    if not (B / "e1_items.jsonl").exists():
        if flagged:
            sh(PY, "scripts/rq2_build_e1_20261204.py", B, N_PER_GENRE, N_POS, excl)
        else:
            B.mkdir(parents=True, exist_ok=True)
            (B / "e1_items.jsonl").write_text((ROOT / "e1_r1/e1_items.jsonl").read_text())
    summary["e1"] = {"scan": json.loads((C1 / "summary_e1scan_sonnet.json").read_text()),
                     "bases_with_replaced_filler": len(flagged), "items": str(B / "e1_items.jsonl")}
    save()
    print(json.dumps(summary["e1"], indent=1), flush=True)
print("PIPELINE V3 DONE", flush=True)
