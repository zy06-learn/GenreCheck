"""RQ2 dimension I2 context dependence (2026-12-09), Claude Sonnet 5.5, pilot or full run.

Target side, ContextCheck (Yin et al., Findings ACL 2026), App. K.5 "Context Dependency Analyzer", prompt verbatim:
  one call per output; grounding document = the whole source (documents joined by blank lines); response = every
  sentence of the output, numbered by its target index ([s0], [s1], ...). Only change: when the output answers a
  question or covers a topic, that text is given first as "[q] Question: ..." / "[q] Topic: ...", so it counts as
  earlier text (K.5: context = earlier text of the response). Result line: "No" or a list like s1,s2.
  A target is context-dependent if its index is listed. Outputs whose earlier sentences are not available (the
  release gives only part of the output) are not sent; their targets form the group "context_incomplete".
Source side, QaDecontext (Newman et al., EMNLP 2023), App. A.6.1 question generation, the same prompt and the same
  passages as E2: a passage is a prose unit, or a whole turn with its speaker label in transcripts; a passage needs
  context if questions are generated ("No questions." = clear). Per target: share of its source-set passages that need
  context. Replies of E2 for an identical passage text are reused, never sent again.
Unparsed replies stay failures.

Usage (project root, ANTHROPIC_API_KEY set):
  envs/main/bin/python scripts/rq2_i2_context_20261209.py OUT_DIR pilot   (25 outputs + 25 targets per genre)
  envs/main/bin/python scripts/rq2_i2_context_20261209.py OUT_DIR full
  env USD_CAP = dollars for this run (no new batch once reached; exit code 3). Reruns resume from the caches.
"""
import ast, csv, hashlib, json, os, random, re, sqlite3, sys, threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT, MODE = Path(sys.argv[1]), sys.argv[2]
assert MODE in ("pilot", "full")
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path("data/benchmark_v2/natural_20261116.jsonl")
R2 = Path("results/next_stage_20261116T000656/data_r2")
TR = Path("results/source_tracing_v51_20261116_full")
DIMS = Path("results/rq2_dimensions_20261204/dimensions.csv")
E2 = [Path("results/rq2_controlled_20261204/v5_e2all/questions.jsonl"), Path("results/rq2_controlled_20261204/v4_e2/questions.jsonl")]
MODEL, PRICE = "claude-sonnet-5-5", (2.00, 10.00)  # $/MTok input, output
THINKING_OFF = {"type": "between_tools"}  # as in the E1/E2 runs: Sonnet 5.5 rejects {"type": "disabled"}
MAX_NEW = {"k5": 4000, "qg": 300}
SEED, PER_GENRE = 20261209, 25
USD_CAP = float(os.environ.get("USD_CAP", "inf"))

K5 = """You are an expert context dependency analyzer for hallucination detection.
Task:
Decide whether each sentence in a response can be fully inferred from the grounding document alone, or whether it requires previous sentences in the response (context) to be properly understood and verified. Judge only context dependency, not factual correctness.
Key Definitions:
• Context = only the earlier sentences in the response.
• Grounding document = the fact source. It is not context.
• If a sentence can be fully understood and verified against the grounding document without earlier response sentences → Not context-dependent.
• If a sentence contains references that cannot be uniquely resolved from the grounding document alone → Context-dependent.
Rules for Context Dependency:
1. Uses pronouns/references (he, she, it, this, these, such, that achievement, former/latter, previous one, the results) that cannot be uniquely resolved from the grounding document.
2. Refers to entities/events introduced only in earlier response sentences.
3. Makes comparisons/summaries that require earlier sentences.
4. Uses ellipsis or implicit carryover from earlier content.
5. If any part of the sentence needs earlier response sentences, mark the whole sentence as context-dependent.
A sentence is not context-dependent if:
• All entities and claims are self-contained.
• Pronouns can be resolved unambiguously using only the grounding document.
• Do not confuse “story continuation” with context dependency. A sentence may flow narratively, but if it can still be checked independently, it is not context-dependent.
• Example: GD: “In 2019, Council formed the 14th Street GID. Resolution 1268 approved the 2021 budget.” Resp: “[s2] Resolution 1268 formally established the GID.” → This claim is contradicted by GD, but it is still self-contained and does not need earlier response sentences.
Output Format:
Analysis: For each sentence, explain why it is / isn’t context-dependent. Result: Either No (if no sentences depend on context) or a comma-separated list like s1,s2 (no spaces).
Quick Checklist:
• Ambiguous pronoun in GD? → Context-dependent
• Refers to entity/event introduced only in earlier response? → Context-dependent
• Uses “this/these/previous/former/latter/such/that achievement/results”? → usually Context-dependent
• Otherwise self-contained? → Not context-dependent
Example
Grounding Document:
Dr. James Wilson is a cardiologist at City Hospital. Dr. Robert Chen is a neurologist at the same hospital. Wilson published a groundbreaking study on heart disease treatment. Chen has been researching brain disorders for 15 years.
Response:
• [s1] Dr. Wilson published an important medical study recently.
• [s2] He has made significant contributions to cardiac medicine.
• [s3] Dr. Chen focuses on neurological research.
Analysis:
• [s1] Not context-dependent — "Dr. Wilson" is clearly identified and the study is mentioned in the grounding document.
• [s2] Context-dependent — "He" is ambiguous because both Dr. Wilson and Dr. Chen are mentioned in the grounding document. We need the previous sentence [s1] to know that "He" refers to Dr. Wilson.
• [s3] Not context-dependent — "Dr. Chen" is clearly identified and his research focus is mentioned in the grounding document.
Result:
s2
Additional Example
Grounding Document:
The forensic team found a single blood trace at the crime scene. The trace contained DNA evidence that matched the suspect’s profile. Laboratory analysis confirmed the trace was fresh, deposited within 24 hours of discovery.
Response:
• [s1] Investigators discovered important physical evidence at the scene.
• [s2] The trace provided crucial DNA information for identification.
• [s3] Laboratory tests confirmed its recent origin.
Analysis:
• [s1] Not context-dependent — "physical evidence" can be inferred from the grounding document mentioning the blood trace.
• [s2] Not context-dependent — "The trace" can be uniquely resolved from the grounding document (only one trace mentioned), and DNA information is explicitly stated.
• [s3] Not context-dependent — "its recent origin" refers back to the trace’s freshness mentioned in the grounding document.
Result:
No
Now, begin the task.
Grounding Document: {GROUNDING_DOCUMENT}
Response: {SENTENCE_BULLETS}"""

QG = """The following text is from a document, but might include language that requires more context to understand. The language might be vague (like "their results" or "he") or might refer to something said earlier (like "that" or "the proposal"). Write questions that ask for clarifications. If the language is clear, write "No questions.".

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


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def span(s):
    return s if isinstance(s, list) else ast.literal_eval(s)


idx = lambda sid: int(re.search(r"/s(\d+)$", sid).group(1))


def segments(doc_text, units):  # verbatim from the E2 builder, so passages (and their prompts) match E2
    us = sorted(units, key=lambda u: u["order"])
    transcript = any(u.get("turn") is not None and u.get("speaker") for u in us)
    groups = []
    for u in us:
        key = u["turn"] if transcript else u["order"]
        if groups and groups[-1][0] == key:
            groups[-1][1].append(u)
        else:
            groups.append((key, [u]))
    bounds = [0]
    for k in range(1, len(groups)):
        prev_end, start = groups[k - 1][1][-1]["end"], groups[k][1][0]["start"]
        gap = doc_text[prev_end:start]
        cut = prev_end + (gap.rfind("\n") + 1 if transcript and "\n" in gap else len(gap) - len(gap.lstrip()))
        bounds.append(cut)
    bounds.append(len(doc_text))
    return [(doc_text[bounds[k]:bounds[k + 1]], [u["id"] for u in groups[k][1]]) for k in range(len(groups))]


def bullets(out, ts):
    """[(label, text)] covering the whole output in order; targets carry their index, text between targets carries
    the missing indices (one label per gap)"""
    ts = sorted(ts, key=lambda t: idx(t["sample_id"]))
    res, pos, prev = [], 0, -1
    for t in ts:
        a, b = span(t["target_span"])
        k = idx(t["sample_id"])
        gap = out[pos:a].strip()
        if gap:
            lab = f"s{prev + 1}" if k - prev == 2 else f"s{prev + 1}-s{k - 1}"
            res.append((lab, gap))
        res.append((f"s{k}", out[a:b].strip()))
        pos, prev = b, k
    tail = out[pos:].strip()
    if tail:
        res.append((f"s{prev + 1}+", tail))
    return res


def parse_k5(t):
    m = list(re.finditer(r"Result\s*:?\s*\**\s*\n?\s*(.+)", t, re.I))
    if not m:
        return None
    r = m[-1].group(1).strip().strip("*` ").strip()
    if re.match(r"^no\b", r, re.I):
        return []
    ks = re.findall(r"\bs(\d+)\b", r)
    return sorted({int(k) for k in ks}) if ks else None


def parse_qg(t):
    t = t.strip()
    if re.search(r"no questions", t, re.I):
        return []
    qs = [re.sub(r"^\s*[-*\d.)]+\s*", "", l).strip() for l in t.splitlines() if l.strip().startswith(("-", "*")) or re.match(r"\s*\d+[.)]", l)]
    qs = [q for q in qs if q.endswith("?")]
    return qs[:3] if qs else None


# ---------------------------------------------------------------- data
nat = jl(DATA)
by_parent = defaultdict(list)
for x in nat:
    by_parent[x["parent_id"]].append(x)
common = {r["id"] for r in csv.DictReader(open(DIMS)) if r["I1_cov_src"] not in ("", None)}
outputs = {o["parent_id"]: o for o in jl(R2 / "outputs.jsonl") if o["parent_id"] in by_parent}
r2t = defaultdict(list)
for t in jl(R2 / "targets.jsonl"):
    if t["parent_id"] in by_parent:
        r2t[t["parent_id"]].append(t)


def complete(p):
    ts = sorted(r2t[p], key=lambda t: idx(t["sample_id"]))
    a = span(ts[0]["target_span"])[0]
    return not (idx(ts[0]["sample_id"]) > 0 and not outputs[p]["output"][:a].strip())


rng = random.Random(SEED)
genres = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
parents = sorted(p for p in by_parent if complete(p) and any(x["id"] in common for x in by_parent[p]))
if MODE == "pilot":
    pick = []
    for g in genres:
        pool = [p for p in parents if by_parent[p][0]["genre"] == g]
        pick += rng.sample(pool, min(PER_GENRE, len(pool)))
    parents = sorted(pick)
    tgt_pool = sorted(i for i in common)
    gen_of = {x["id"]: x["genre"] for x in nat}
    src_targets = []
    for g in genres:
        pool = [i for i in tgt_pool if gen_of[i] == g]
        src_targets += rng.sample(pool, PER_GENRE)
    src_targets = sorted(src_targets)
else:
    src_targets = sorted(common)

jobs = []  # (task, key, prompt, meta)
for p in parents:
    x0 = by_parent[p][0]
    q = x0["query"] if x0["query"] not in (None, "None", "") else None
    lines = ([f"• [q] {'Question' if x0['query_type'] == 'question' else 'Topic'}: {q}"] if q else []) + \
            [f"• [{lab}] {txt}" for lab, txt in bullets(outputs[p]["output"], r2t[p])]
    prompt = K5.replace("{GROUNDING_DOCUMENT}", "\n" + "\n\n".join(x0["sources"]) + "\n").replace("{SENTENCE_BULLETS}", "\n" + "\n".join(lines))
    jobs.append(("k5", p, prompt, {"parent_id": p, "genre": x0["genre"]}))

plan, run = sqlite3.connect(TR / "plan.sqlite"), sqlite3.connect(TR / "run.sqlite")
src_of = dict(plan.execute("select sample_id, source_id from items"))
want = set(src_targets)
sset = {sid: json.loads(res).get("source_set", []) for sid, res in run.execute("select sample_id, result from annotations") if sid in want}
nat_by_id = {x["id"]: x for x in nat}
tgt_passages, seen_passage = {}, set()
for sid in sorted(src_targets, key=lambda s: src_of.get(s, "")):
    x, src = nat_by_id[sid], src_of[sid]
    units = json.loads(plan.execute("select units_json from sources where source_id=?", (src,)).fetchone()[0])
    by_doc = defaultdict(list)
    for u in units:
        by_doc[u["doc"]].append(u)
    ids = set(sset.get(sid, []))
    keys = []
    for d, us in by_doc.items():
        for k, (text, uids) in enumerate(segments(x["sources"][d], us)):
            if ids & set(uids) and text.strip():
                key = f"{src}|d{d}|p{k}"
                keys.append(key)
                if key not in seen_passage:
                    seen_passage.add(key)
                    jobs.append(("qg", key, QG.format(snippet=text.strip()), {"text": text.strip()}))
    tgt_passages[sid] = keys

# ---------------------------------------------------------------- calls
H = lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest()
PARSE = {"k5": parse_k5, "qg": parse_qg}
cache_p = OUT / "cache.jsonl"
done = {}
if cache_p.exists():
    for r in jl(cache_p):
        r["parsed"] = PARSE[r["task"]](r["reply"])
        done[(r["task"], r["key"])] = r
e2 = {}
for p in E2:
    for r in jl(p):
        if r.get("questions") is not None:
            e2.setdefault(r["text"], r["questions"])
reused = 0
with open(cache_p, "a", encoding="utf-8") as cf:
    for task, key, prompt, meta in jobs:
        if task == "qg" and (task, key) not in done and meta["text"] in e2:
            qs = e2[meta["text"]]
            reply = "\n".join(f"- {q}" for q in qs) if qs else "No questions."
            r = {"task": task, "key": key, "reply": reply, "usage": {"in": 0, "out": 0}, "h": H(prompt), "reused_e2": True}
            cf.write(json.dumps(r, ensure_ascii=False) + "\n"); r["parsed"] = qs; done[(task, key)] = r; reused += 1
pending = [j for j in jobs if (j[0], j[1]) not in done]
if os.environ.get("SMOKE"):  # first N jobs of each task only
    n = int(os.environ["SMOKE"])
    pending = [j for j in pending if j[0] == "k5"][:n] + [j for j in pending if j[0] == "qg"][:n]
print(json.dumps({"jobs_k5": sum(j[0] == "k5" for j in jobs), "jobs_qg": sum(j[0] == "qg" for j in jobs),
                  "qg_reused_from_e2": reused, "pending": len(pending)}), flush=True)

if os.environ.get("DRY"):  # write example prompts and a token estimate (cl100k), send nothing
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    est = Counter()
    for task, key, prompt, meta in pending:
        est[task] += len(enc.encode(prompt, disallowed_special=()))
    (OUT / "dry_examples.txt").write_text("\n\n=====\n\n".join(j[2] for j in [pending[0]] + [j for j in pending if j[0] == "qg"][:1]))
    print(json.dumps({"est_input_tokens": dict(est)}))
    sys.exit(0)


class Sonnet:
    def __init__(self):
        import anthropic
        self.client, self.usd, self.lock = anthropic.Anthropic(max_retries=8), 0.0, threading.Lock()

    def one(self, job):
        task, key, prompt, meta = job
        r = self.client.messages.create(model=MODEL, max_tokens=MAX_NEW[task], thinking=THINKING_OFF,
                                        messages=[{"role": "user", "content": prompt}])
        with self.lock:
            self.usd += (r.usage.input_tokens * PRICE[0] + r.usage.output_tokens * PRICE[1]) / 1e6
        return "".join(b.text for b in r.content if b.type == "text"), {"in": r.usage.input_tokens, "out": r.usage.output_tokens}, r.stop_reason


capped = False
model = Sonnet() if pending else None
with open(cache_p, "a", encoding="utf-8") as cf, ThreadPoolExecutor(16) as ex:
    for c in range(0, len(pending), 256):
        if model.usd >= USD_CAP:
            capped = True
            print(f"spend cap ${USD_CAP} reached (${model.usd:.2f}); stopping", flush=True)
            break
        part = pending[c:c + 256]
        for job, (text, usage, stop) in zip(part, ex.map(model.one, part)):
            r = {"task": job[0], "key": job[1], "reply": text, "usage": usage, "stop": stop, "h": H(job[2])}
            cf.write(json.dumps(r, ensure_ascii=False) + "\n"); r["parsed"] = PARSE[job[0]](text); done[(job[0], job[1])] = r
        cf.flush()
        print(f"{min(c + 256, len(pending))}/{len(pending)} calls, ${model.usd:.2f}", flush=True)
if capped:
    sys.exit(3)

# ---------------------------------------------------------------- per-target table
cols = ["id", "genre", "faithful", "I2_tgt", "I2_tgt_status", "I2_src_share", "I2_src_passages", "I2_src_failed"]
in_k5 = {p for t, p, _, _ in jobs if t == "k5"}
with open(OUT / "i2_context.csv", "w", newline="", encoding="utf-8") as fo:
    w = csv.DictWriter(fo, fieldnames=cols)
    w.writeheader()
    for x in nat:
        sid = x["id"]
        if sid not in common or (x["parent_id"] not in in_k5 and sid not in tgt_passages):
            continue
        row = {"id": sid, "genre": x["genre"], "faithful": int(x["faithful"] in (True, "True"))}
        if x["parent_id"] in in_k5:
            r = done.get(("k5", x["parent_id"]))
            if r is None or r["parsed"] is None:
                row["I2_tgt_status"] = "failed"
            else:
                row["I2_tgt"], row["I2_tgt_status"] = int(idx(sid) in r["parsed"]), "ok"
        elif MODE == "full":
            row["I2_tgt_status"] = "context_incomplete"
        if sid in tgt_passages:
            ps = [done.get(("qg", k)) for k in tgt_passages[sid]]
            ok = [r for r in ps if r is not None and r["parsed"] is not None]
            row.update(I2_src_passages=len(ps), I2_src_failed=len(ps) - len(ok),
                       I2_src_share=(sum(1 for r in ok if r["parsed"]) / len(ok)) if ok else None)
        w.writerow(row)
spent = sum(r["usage"]["in"] * PRICE[0] + r["usage"]["out"] * PRICE[1] for r in done.values()) / 1e6
summ = {"mode": MODE, "k5_calls": sum(1 for k in done if k[0] == "k5"),
        "k5_unparsed": sum(1 for k, r in done.items() if k[0] == "k5" and r["parsed"] is None),
        "k5_max_tokens_stops": sum(1 for k, r in done.items() if k[0] == "k5" and r.get("stop") == "max_tokens"),
        "qg_passages": sum(1 for k in done if k[0] == "qg"), "qg_reused_from_e2": sum(1 for r in done.values() if r.get("reused_e2")),
        "qg_unparsed": sum(1 for k, r in done.items() if k[0] == "qg" and r["parsed"] is None), "usd_total_in_cache": round(spent, 4)}
(OUT / "summary.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ))
