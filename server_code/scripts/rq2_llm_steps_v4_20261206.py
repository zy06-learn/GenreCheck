"""LLM steps for the RQ2 controlled items, v4 (2026-12-06): identical to v3 (same prompts, model, parsing), plus
(a) identical prompts are sent once and the reply is reused for every job with that prompt (many targets share a
source, so the same passage with the same preceding text recurs), and (b) a spend cap: env USD_CAP (dollars for this
run); no new batch is sent once it is reached and the script exits with code 3.

v3 description: LLM steps for the RQ2 controlled items, v3 (2026-12-06, user decisions): program first, ONE check with Claude
Sonnet 5.5, then Sonnet fixes only the items that fail; no re-check. Each experiment follows a published pipeline
that has this same check-then-fix shape:

E1  NoLiMa (Modarressi et al., ICML 2025, Sec. 3.1, Fig. 1): the haystack is built by program, an LLM scans it in
    1,000-character chunks (800 stride) and answers from the chunk only, by direct mention or strong inference,
    with an explanation, or writes N/A (4 shots, 2 with an answer and 2 N/A); flagged text is removed. NoLiMa asks a
    question; here the question is whether the chunk supports or contradicts the target claim. Fix: the flagged
    filler document is replaced by program (rq2_build_e1 with an exclusion list).
E2  QaDecontext (Newman et al., EMNLP 2023, Sec. 5.2, App. A.6.1-A.6.3): (1) question generation on the snippet
    alone - clarifying questions, or "No questions." when the language is clear (= the check); (2) question
    answering from the document ("No answer." if not found); (3) rewriting: the answers are added in square brackets
    (Chicago-style quotation), no other word changed. The prompts are those of App. A.6 with the paper-specific
    guidelines (citations, tables, "expert NLP scientist") removed, because our sources are not scientific papers.

Tasks: e1scan (INPUT = E1 items), e2qg (INPUT = passage jobs), e2qa (INPUT = OUT_DIR/questions.jsonl, written by
e2qg), e2rw (INPUT = OUT_DIR/answers.jsonl, written by e2qa). Results cached per task; reruns resume.
Usage (project root, ANTHROPIC_API_KEY set): python3 scripts/rq2_llm_steps_v3_20261206.py TASK INPUT OUT_DIR [LIMIT]
"""
import json, re, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TASK, INP, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else None
OUT.mkdir(parents=True, exist_ok=True)
MODEL, PRICE = "claude-sonnet-5-5", (2.00, 10.00)  # $/MTok input, output
THINKING_OFF = {"type": "between_tools"}  # Sonnet 5.5 rejects {"type": "disabled"}
MAX_NEW = {"e1scan": 400, "e2qg": 300, "e2qa": 200, "e2rw": 600}

E1SCAN = """You'll be given a text snippet and a claim afterward. You must decide, based only on the information in the text snippet, whether the snippet supports or contradicts the claim. The decision should either be based on a *direct mention* or a *strong inference*. IMPORTANT: The response should include an explanation leading to the final answer, ending with "Answer: supports" or "Answer: contradicts", or, if the snippet neither supports nor contradicts the claim, write N/A.

Snippet: The council met on Tuesday evening. After a short debate, the members voted seven to two to fund the new library on Elm Street.
Claim: The council approved funding for the Elm Street library.
Explanation: The snippet directly states that the council voted seven to two to fund the library on Elm Street.
Answer: supports

Snippet: Maria said she had never been to Lisbon, although her brother travels there every summer for work.
Claim: Maria visited Lisbon last summer.
Explanation: The snippet directly states that Maria has never been to Lisbon, which contradicts the claim.
Answer: contradicts

Snippet: The bakery opens at seven. Customers usually queue for the sourdough, which sells out before noon.
Claim: The museum extended its opening hours in March.
N/A

Snippet: A: Did you finish the report? B: Almost, I just need the sales figures from Tom.
Claim: The flight to Denver was delayed by two hours.
N/A

Snippet: {chunk}
Claim: {claim}"""

E2QG = """The following text is from a document, but might include language that requires more context to understand. The language might be vague (like "their results" or "he") or might refer to something said earlier (like "that" or "the proposal"). Write questions that ask for clarifications. If the language is clear, write "No questions.".

Guidelines:
* Write the one, two, or three most important questions. Do not write unimportant questions.
* Do not ask questions whose answer is in the snippet.
* A speaker label at the start (like "Anna:") tells who is speaking; do not ask who the speaker is.

Example:
Snippet: "In spirit, their system comes closest to our model; however, they do not address the problem of type compatibility."
Questions:
- Whose system is "their system"?
- What is "our model"?

Example:
Snippet: "The museum on Elm Street opened in 1998 and is free on Sundays."
Questions:
No questions.

Snippet: "{snippet}"
Questions:"""

E2QA = """Using the given information from the document, answer the question about "text snippet" below.

Text that comes before the snippet in the document: "{context}"

Text snippet: "{snippet}"

Given the above information, please answer the following question. Keep your answer concise and informative. It should be at most a sentence long. If you cannot find the answer, then write "No answer.":
Question: {question}"""

E2RW = """The following "text snippet" will be quoted in an article using the Chicago Manual of Style. The following questions were answered using information from the document. Rewrite the "text snippet" into quote format by adding the answers in-between square brackets.

Information from the document:
{qa}

Text snippet: "{snippet}"

Instructions:
Using the given information, please rewrite the text snippet by adding additional information into square brackets.
For example: the snippet "He agreed" becomes "He [John Park] agreed".
For example: the snippet "Anna: I second that." becomes "Anna: I second that [the motion to extend the bus lane]."
* Do not change, remove or reorder any other words of the snippet, and keep a speaker label at the start exactly as it is.
* Do not add any information that is not in the answers.
Rewritten snippet:"""


def chunks(text, size=1000, stride=800):
    out, i = [], 0
    while True:
        out.append(text[i:i + size])
        if i + size >= len(text):
            return out
        i += stride


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def jobs():
    rows = load(INP)
    if TASK == "e1scan":
        top = {}
        for y in rows:
            e = y["e1"]
            if e["level"] != "orig" and e["position"] == "start" and (e["base_id"] not in top or e["level"] > top[e["base_id"]]["e1"]["level"]):
                top[e["base_id"]] = y
        for bid, y in sorted(top.items()):
            n0 = len(y["sources"]) - y["e1"]["filler_docs"]
            for d, doc in enumerate(y["sources"][n0:]):
                for c, ch in enumerate(chunks(doc)):
                    yield f"{bid}|d{d}|c{c}", E1SCAN.format(chunk=ch, claim=y["summary"]), {"base_id": bid, "key": y["e1"]["filler_keys"][d]}
    elif TASK == "e2qg":
        for r in rows:
            yield r["job_id"], E2QG.format(snippet=r["text"]), {"job_id": r["job_id"]}
    elif TASK == "e2qa":
        for r in rows:
            for k, q in enumerate(r["questions"]):
                yield f"{r['job_id']}|q{k}", E2QA.format(context=r["context"] or "(none)", snippet=r["text"], question=q), {"job_id": r["job_id"], "q": k}
    elif TASK == "e2rw":
        for r in rows:
            qa = "\n".join(f"Question: {q}\nAnswer: {a}" for q, a in zip(r["questions"], r["answers"]))
            yield r["job_id"], E2RW.format(qa=qa, snippet=r["text"]), {"job_id": r["job_id"]}


def parse(t):
    t = t.strip()
    if TASK == "e1scan":
        m = re.search(r"Answer:\s*(supports|contradicts)", t, re.I)
        return {"flag": True} if m else ({"flag": False} if re.search(r"N/?A", t) else None)
    if TASK == "e2qg":
        if re.search(r"no questions", t, re.I):
            return {"questions": []}
        qs = [re.sub(r"^\s*[-*\d.)]+\s*", "", l).strip() for l in t.splitlines() if l.strip().startswith(("-", "*")) or re.match(r"\s*\d+[.)]", l)]
        qs = [q for q in qs if q.endswith("?")]
        return {"questions": qs[:3]} if qs else None
    if TASK == "e2qa":
        return {"answer": None} if re.search(r"no answer", t, re.I) else ({"answer": t} if t else None)
    if TASK == "e2rw":
        t = t.strip().strip('"').strip()
        return {"rewritten": t} if t else None


class Sonnet:
    def __init__(self):
        import anthropic
        self.client, self.usd, self.lock = anthropic.Anthropic(max_retries=8), 0.0, threading.Lock()

    def one(self, prompt):
        r = self.client.messages.create(model=MODEL, max_tokens=MAX_NEW[TASK], thinking=THINKING_OFF,
                                        messages=[{"role": "user", "content": prompt}])
        with self.lock:
            self.usd += (r.usage.input_tokens * PRICE[0] + r.usage.output_tokens * PRICE[1]) / 1e6
        return "".join(b.text for b in r.content if b.type == "text"), {"in": r.usage.input_tokens, "out": r.usage.output_tokens}


cache = OUT / f"cache_{TASK}.jsonl"
done = {}
if cache.exists():
    for l in open(cache):
        r = json.loads(l); r["parsed"] = parse(r["reply"])
        if r["parsed"] is not None:
            done[r["key"]] = r
import hashlib, os
H = lambda p: hashlib.sha1(p.encode("utf-8")).hexdigest()
USD_CAP = float(os.environ.get("USD_CAP", "inf"))
all_jobs = [j for n, j in enumerate(jobs()) if LIMIT is None or n < LIMIT]
by_hash = {}  # prompt hash -> parsed cached reply, from jobs already done (old rows carry no hash: rebuilt here)
for key, prompt, meta in all_jobs:
    if key in done:
        by_hash.setdefault(H(prompt), done[key])
for r in done.values():
    if r.get("h"):
        by_hash.setdefault(r["h"], r)
pending = [j for j in all_jobs if j[0] not in done]
with open(cache, "a") as cf:
    reused = 0
    for key, prompt, meta in pending:  # duplicates of prompts already answered: no call
        h = H(prompt)
        if h in by_hash:
            o = by_hash[h]
            r = {"key": key, "meta": meta, "reply": o["reply"], "parsed": parse(o["reply"]), "usage": {"in": 0, "out": 0},
                 "h": h, "reused_from": o["key"]}
            cf.write(json.dumps(r, ensure_ascii=False) + "\n"); done[key] = r; reused += 1
    print(f"{TASK} reused {reused} replies of identical prompts", flush=True)
pending = [j for j in pending if j[0] not in done]
uniq = {}
for key, prompt, meta in pending:
    uniq.setdefault(H(prompt), []).append((key, prompt, meta))
groups = list(uniq.values())
model = Sonnet() if groups else None
capped = False
with open(cache, "a") as cf, ThreadPoolExecutor(16) as ex:
    for c in range(0, len(groups), 512):
        if model.usd >= USD_CAP:
            capped = True
            print(f"{TASK} spend cap ${USD_CAP} reached (${model.usd:.2f}); stopping", flush=True)
            break
        part = groups[c:c + 512]
        for grp, (text, usage) in zip(part, ex.map(model.one, [g[0][1] for g in part])):
            for n, (key, prompt, meta) in enumerate(grp):
                r = {"key": key, "meta": meta, "reply": text, "parsed": parse(text),
                     "usage": usage if n == 0 else {"in": 0, "out": 0}, "h": H(prompt)}
                cf.write(json.dumps(r, ensure_ascii=False) + "\n"); done[key] = r
        cf.flush()
        print(f"{TASK} {min(c + 512, len(groups))}/{len(groups)} unique prompts, ${model.usd:.2f}", flush=True)
if capped:
    sys.exit(3)

summ = {"task": TASK, "calls": len(done), "unparsed": sum(r["parsed"] is None for r in done.values()),
        "usd_this_run": round(model.usd, 4) if model else 0.0}
rows = {r.get("job_id"): r for r in load(INP)} if TASK != "e1scan" else {}
if TASK == "e1scan":
    excl = {(r["meta"]["base_id"], *r["meta"]["key"]) for r in done.values() if r["parsed"] is None or r["parsed"]["flag"]}
    with open(OUT / "exclude.jsonl", "w") as f:
        for b, s, d in sorted(excl):
            f.write(json.dumps({"base_id": b, "source_id": s, "doc": d}) + "\n")
    summ.update(flagged_chunks=sum(1 for r in done.values() if r["parsed"] is None or r["parsed"]["flag"]),
                excluded_docs=len(excl), bases_with_flags=len({k[0] for k in excl}))
elif TASK == "e2qg":
    with open(OUT / "questions.jsonl", "w", encoding="utf-8") as f:
        for jid, r in rows.items():
            p = done.get(jid, {}).get("parsed")
            f.write(json.dumps({**r, "questions": p["questions"] if p else None}, ensure_ascii=False) + "\n")
    qs = [done[j]["parsed"]["questions"] for j in rows if j in done and done[j]["parsed"] is not None]
    summ.update(clear=sum(1 for q in qs if not q), need_clarification=sum(1 for q in qs if q))
elif TASK == "e2qa":
    with open(OUT / "answers.jsonl", "w", encoding="utf-8") as f:
        for jid, r in rows.items():
            ans = [(done.get(f"{jid}|q{k}", {}).get("parsed") or {}).get("answer") for k in range(len(r["questions"]))]
            f.write(json.dumps({**r, "answers": ans}, ensure_ascii=False) + "\n")
    summ.update(questions=len(done), unanswered=sum(1 for r in done.values() if (r["parsed"] or {}).get("answer") is None))
elif TASK == "e2rw":
    with open(OUT / "rewrites.jsonl", "w", encoding="utf-8") as f:
        for jid, r in rows.items():
            p = done.get(jid, {}).get("parsed")
            f.write(json.dumps({**r, "rewritten": p["rewritten"] if p else None}, ensure_ascii=False) + "\n")
(OUT / f"summary_{TASK}.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ))
