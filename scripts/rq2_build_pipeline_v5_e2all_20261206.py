"""RQ2 E2 on ALL natural data (user decision 2026-12-06): the v4 E2 flow (QaDecontext, Sonnet 5.5; program rules:
hedged answers count as unanswered, removing the brackets must give the original words) on every analysis target with
2+ places, instead of a 150-per-genre sample; then a deletion report (why each target lost its moved conditions).

Inputs (program stage, already built): ROOT/e2all_build_20261206/e2_items.jsonl, ROOT/e2all_plan_20261206/rewrite_jobs.jsonl.
The v4 caches are copied in first (same job ids, same prompts), so the 6,202 passages done in v4 are not asked again.
Spend cap for the whole run: USD_TOTAL (default 230), counted from the new cache rows; a step that reaches it stops,
and the pipeline prints "PIPELINE V5 CAPPED" (rerun the same command to resume after a new approval).
Usage (project root, ANTHROPIC_API_KEY set): python3 scripts/rq2_build_pipeline_v5_e2all_20261206.py ROOT
"""
import csv, json, os, re, shutil, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1])
PY, STEPS = "envs/main/bin/python", "scripts/rq2_llm_steps_v4_20261206.py"
ITEMS, JOBS = ROOT / "e2all_build_20261206/e2_items.jsonl", ROOT / "e2all_plan_20261206/rewrite_jobs.jsonl"
E2 = ROOT / "v5_e2all"
E2.mkdir(parents=True, exist_ok=True)
USD_TOTAL = float(os.environ.get("USD_TOTAL", "230"))
PRICE = (2.00, 10.00)
for t in ("e2qg", "e2qa", "e2rw"):
    if not (E2 / f"cache_{t}.jsonl").exists() and (ROOT / f"v4_e2/cache_{t}.jsonl").exists():
        shutil.copyfile(ROOT / f"v4_e2/cache_{t}.jsonl", E2 / f"cache_{t}.jsonl")


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def dump(rows, p):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def spent():  # dollars of the calls made by this run (new rows carry "h"; copied v4 rows do not)
    usd = 0.0
    for t in ("e2qg", "e2qa", "e2rw"):
        p = E2 / f"cache_{t}.jsonl"
        if p.exists():
            for l in open(p):
                r = json.loads(l)
                if "h" in r:
                    usd += (r["usage"]["in"] * PRICE[0] + r["usage"]["out"] * PRICE[1]) / 1e6
    return usd


def step(task, inp):
    if (E2 / f"summary_{task}.json").exists():
        return
    cap = USD_TOTAL - spent()
    print(f">> {task} (cap left ${cap:.2f})", flush=True)
    rc = subprocess.run([PY, STEPS, task, str(inp), str(E2)], env={**os.environ, "USD_CAP": f"{cap:.4f}"}).returncode
    if rc == 3:
        print(f"spent ${spent():.2f}\nPIPELINE V5 CAPPED", flush=True); sys.exit(3)
    if rc != 0:
        raise SystemExit(f"{task} failed rc={rc}")


norm = lambda s: " ".join(s.split())
soft = lambda s: re.sub(r"\s+", "", s.translate(str.maketrans("‘’“”–—", "''\"\"--")).replace("''", '"'))
unbr = lambda s: re.sub(r"\s*\[[^\]]*\]", "", s)
HEDGE = re.compile(r"\b(likely|probably|possibly|presumably|perhaps|maybe|unclear|it seems|seems to|might|may be|"
                   r"could be|not (?:explicitly )?(?:specified|stated|mentioned|said|clear)|"
                   r"(?:does|do|did)n'?t (?:specify|say|state|mention)|(?:does|do|did) not (?:specify|say|state|mention))\b", re.I)

step("e2qg", JOBS)
qrows = load(E2 / "questions.jsonl")
need = [r for r in qrows if r["questions"]]
dump(need, E2 / "need_clarification.jsonl")
step("e2qa", E2 / "need_clarification.jsonl")
arows = {r["job_id"]: r for r in load(E2 / "answers.jsonl")}
answered = [{**r, "answers": r["answers"]} for r in arows.values()
            if all(a is not None and not HEDGE.search(a) for a in r["answers"])]
dump(answered, E2 / "answered.jsonl")
step("e2rw", E2 / "answered.jsonl")
rw = {r["job_id"]: r for r in load(E2 / "rewrites.jsonl")}

# ---------------------------------------------------------------- per-passage outcome
why, final, final_soft = {}, {}, {}
for r in qrows:
    j = r["job_id"]
    if r["questions"] is None:
        why[j] = "check_unparsed"
    elif not r["questions"]:
        why[j] = "clear_as_is"; final[j] = final_soft[j] = r["text"]
    elif any(a is None for a in arows[j]["answers"]):
        why[j] = "no_answer"
    elif any(HEDGE.search(a) for a in arows[j]["answers"]):
        why[j] = "hedged_answer"
    elif rw.get(j, {}).get("rewritten") is None:
        why[j] = "rewrite_unparsed"
    elif norm(unbr(rw[j]["rewritten"])) == norm(r["text"]):
        why[j] = "rewritten_with_brackets"; final[j] = final_soft[j] = rw[j]["rewritten"]
    elif soft(unbr(rw[j]["rewritten"])) == soft(r["text"]):
        why[j] = "changed_only_quotes_or_spaces"; final_soft[j] = rw[j]["rewritten"]
    else:
        why[j] = "changed_original_words"
(E2 / "final_texts.json").write_text(json.dumps(final, ensure_ascii=False))
(E2 / "final_texts_quote_lenient.json").write_text(json.dumps(final_soft, ensure_ascii=False))
if not (E2 / "e2d_items.jsonl").exists():
    print(">> apply", flush=True)
    subprocess.run([PY, "scripts/rq2_build_e2d_20261205.py", "apply", str(ITEMS), str(E2), str(E2 / "final_texts.json")], check=True)

# ---------------------------------------------------------------- deletion report
rep = {"spent_usd_this_run": round(spent(), 2)}
dim = {r["id"]: r for r in csv.DictReader(open("results/rq2_dimensions_20261204/dimensions.csv"))}
pre = defaultdict(Counter)
for l in open("data/benchmark_v2/natural_20261116.jsonl", encoding="utf-8"):
    x = json.loads(l); r = dim.get(x["id"])
    s = ("a_not_traced" if not r else "b_noncheckable" if r["noncheckable"] == "1" else
         "c_no_source_location" if not r["L2a_places"] else "d_one_place" if int(r["L2a_places"]) < 2 else "e_two_plus_places")
    pre[x["genre"]][s] += 1; pre["ALL"][s] += 1
rep["stage1_targets"] = {g: dict(sorted(c.items())) for g, c in sorted(pre.items())}
base = {}
for l in open(ITEMS, encoding="utf-8"):
    y = json.loads(l); e = y["e2"]
    if e["condition"] == "orig":
        base[e["base_id"]] = {"genre": y["genre"], "mode": e["move_unit"], "runs": e["n_places"]}
jobs_of = defaultdict(lambda: {"place": [], "dummy": []})
for r in qrows:
    jobs_of[r["base_id"]]["place" if r["role"] == "place" else "dummy"].append(r["job_id"])
OK = ("clear_as_is", "rewritten_with_brackets")
st, st_soft, reasons, nfail, bynp = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter), Counter(), defaultdict(Counter)
ctl = defaultdict(Counter)
for b, x in base.items():
    g = x["genre"]
    for lenient, S in ((False, st), (True, st_soft)):
        ok = lambda j: why[j] in OK or (lenient and why[j] == "changed_only_quotes_or_spaces")
        if x["runs"] < 2:
            s = "1_places_in_one_block"
        elif x["mode"] == "document":
            s = "2_kept_whole_document_move"
        else:
            P, D = jobs_of[b]["place"], jobs_of[b]["dummy"]
            bad = [j for j in P if not ok(j)]
            s = "3_lost_llm" if bad else "4_kept_segment_move"
            if not lenient:
                bynp[min(len(P), 6)][s] += 1
                if bad:
                    nfail[min(len(bad), 4)] += 1
                    for k in sorted({why[j] for j in bad}):
                        reasons[g][k] += 1; reasons["ALL"][k] += 1
                else:
                    c = "with_control" if D and all(ok(j) for j in D) else "no_control"
                    ctl[g][c] += 1; ctl["ALL"][c] += 1
        S[g][s] += 1; S["ALL"][s] += 1
rep["stage2_bases_strict"] = {g: dict(sorted(c.items())) for g, c in sorted(st.items())}
rep["stage2_bases_quote_lenient"] = {g: dict(sorted(c.items())) for g, c in sorted(st_soft.items())}
rep["kept_segment_bases_control"] = {g: dict(c) for g, c in sorted(ctl.items())}
rep["lost_bases_reason_present"] = {g: dict(c.most_common()) for g, c in sorted(reasons.items())}
rep["lost_bases_by_n_failed_passages"] = {("4+" if k == 4 else str(k)): v for k, v in sorted(nfail.items())}
rep["segment_bases_kept_by_n_place_passages"] = {("6+" if k == 6 else str(k)): f"{c['4_kept_segment_move']}/{sum(c.values())}"
                                                 for k, c in sorted(bynp.items())}
pz = defaultdict(Counter)
for r in qrows:
    pz[f"{r['genre']}|{r['role']}"][why[r["job_id"]]] += 1; pz[f"ALL|{r['role']}"][why[r["job_id"]]] += 1
rep["passages_outcome"] = {k: dict(c.most_common()) for k, c in sorted(pz.items())}
rep["build"] = json.loads((E2 / "e2d_summary.json").read_text())
(E2 / "deletion_report.json").write_text(json.dumps(rep, indent=1))
print(json.dumps({k: rep[k] for k in ("spent_usd_this_run", "stage2_bases_strict", "lost_bases_by_n_failed_passages")}, indent=1))
print("PIPELINE V5 DONE", flush=True)
