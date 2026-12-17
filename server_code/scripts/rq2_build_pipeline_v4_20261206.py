"""RQ2 controlled items, pipeline v4 (2026-12-06, user decisions): program first, one Claude Sonnet 5.5 check, Sonnet
fixes only what fails, no re-check; E2 follows QaDecontext (EMNLP 2023), E1 follows NoLiMa (ICML 2025). Steps in
rq2_llm_steps_v3_20261206.py.

E2  every moved passage of the 2026-12-04 program build (places and control dummies, with the text before it):
    question generation on the passage alone; "No questions." -> kept as is; otherwise each question is answered from
    the text before the passage (QaDecontext: "If you cannot find the answer, then write 'No answer.'"; a program
    rule also treats hedged answers - "likely", "doesn't specify", "probably", ... - as no answer, because an
    inferred answer would add information the document does not state); if every question is answered the
    passage is rewritten with the answers in square
    brackets, and a program check requires that removing the bracketed additions gives back the original passage
    word for word; a passage with an unanswered question, or a rewrite that fails the check, cannot be used, and its
    base item keeps only the natural condition. Final texts are the same in every condition of a base item:
    orig (natural), d_orig (final texts in place = baseline), d_gathered, d_spread, d_control.
E1  the filler of every base item is scanned once (largest level, which contains the filler of all levels); filler
    documents with a flagged chunk are replaced by rebuilding E1 with them excluded; no rescan.
Usage (project root, ANTHROPIC_API_KEY set): python3 scripts/rq2_build_pipeline_v4_20261206.py ROOT
"""
import json, re, subprocess, sys
from collections import Counter
from pathlib import Path

ROOT = Path(sys.argv[1])
PY, STEPS = "envs/main/bin/python", "scripts/rq2_llm_steps_v3_20261206.py"
summary_path = ROOT / "summary_v4.json"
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


norm = lambda s: " ".join(s.split())

# ------------------------------------------------------------------------------------------------ E2
E2 = ROOT / "v4_e2"
E2.mkdir(parents=True, exist_ok=True)
jobs = load(ROOT / "v2_e2d/rewrite_jobs.jsonl")
if not (E2 / "summary_e2qg.json").exists():
    sh(PY, STEPS, "e2qg", ROOT / "v2_e2d/rewrite_jobs.jsonl", E2)
qrows = load(E2 / "questions.jsonl")
need = [r for r in qrows if r["questions"]]
dump(need, E2 / "need_clarification.jsonl")
if need and not (E2 / "summary_e2qa.json").exists():
    sh(PY, STEPS, "e2qa", E2 / "need_clarification.jsonl", E2)
arows = load(E2 / "answers.jsonl") if need else []
HEDGE = re.compile(r"\b(likely|probably|possibly|presumably|perhaps|maybe|unclear|it seems|seems to|might|may be|"
                   r"could be|not (?:explicitly )?(?:specified|stated|mentioned|said|clear)|"
                   r"(?:does|do|did)n'?t (?:specify|say|state|mention)|(?:does|do|did) not (?:specify|say|state|mention))\b", re.I)
for r in arows:
    r["answers"] = [None if a is None or HEDGE.search(a) else a for a in r["answers"]]
answered = [r for r in arows if all(a is not None for a in r["answers"])]
dump(answered, E2 / "answered.jsonl")
if answered and not (E2 / "summary_e2rw.json").exists():
    sh(PY, STEPS, "e2rw", E2 / "answered.jsonl", E2)
rw = {r["job_id"]: r for r in load(E2 / "rewrites.jsonl")} if answered else {}
final, why = {}, Counter()
for r in qrows:
    jid = r["job_id"]
    if r["questions"] is None:
        why["check_unparsed"] += 1
    elif not r["questions"]:
        final[jid] = r["text"]; why["clear_as_is"] += 1
    elif jid not in rw:
        why["unanswered_question"] += 1
    elif rw[jid]["rewritten"] is None:
        why["rewrite_unparsed"] += 1
    elif norm(re.sub(r"\s*\[[^\]]*\]", "", rw[jid]["rewritten"])) != norm(r["text"]):
        why["rewrite_changed_original_words"] += 1
    else:
        final[jid] = rw[jid]["rewritten"]; why["rewritten_with_brackets"] += 1
(E2 / "final_texts.json").write_text(json.dumps(final, ensure_ascii=False))
if not (E2 / "e2d_items.jsonl").exists():
    sh(PY, "scripts/rq2_build_e2d_20261205.py", "apply", ROOT / "e2_build/e2_items.jsonl", E2, E2 / "final_texts.json")
g = Counter((r["genre"], r["job_id"] in final) for r in qrows)
summary["e2"] = {"passages": len(qrows), "outcome": dict(why),
                 "usable_passages_by_genre": {x: f"{g[(x, True)]}/{g[(x, True)] + g[(x, False)]}" for x in sorted({r['genre'] for r in qrows})},
                 "build": json.loads((E2 / "e2d_summary.json").read_text())}
save()
print(json.dumps(summary["e2"], indent=1), flush=True)

# ------------------------------------------------------------------------------------------------ E1
C1 = ROOT / "v4_check_e1"
if not (C1 / "summary_e1scan.json").exists():
    sh(PY, STEPS, "e1scan", ROOT / "e1_r1/e1_items.jsonl", C1)
flagged = {json.loads(l)["base_id"] for l in open(C1 / "exclude.jsonl")}
B = ROOT / "v4_e1"
if not (B / "e1_items.jsonl").exists():
    if flagged:
        sh(PY, "scripts/rq2_build_e1_20261204.py", B, 150, 50, C1 / "exclude.jsonl")
    else:
        B.mkdir(parents=True, exist_ok=True)
        (B / "e1_items.jsonl").write_text((ROOT / "e1_r1/e1_items.jsonl").read_text())
summary["e1"] = {"scan": json.loads((C1 / "summary_e1scan.json").read_text()),
                 "bases_with_replaced_filler": len(flagged), "items": str(B / "e1_items.jsonl")}
save()
print(json.dumps(summary["e1"], indent=1))
print("PIPELINE V4 DONE", flush=True)
