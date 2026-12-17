"""2026-12-13 robustness copy: the I2 v2 pilot sample re-annotated by Claude Opus 5.5 (cross-model agreement).
Only the model, its price and its thinking setting differ from rq2_i2_context_v2_20261209.py: Opus 5.5 accepts
neither thinking "disabled" nor "between_tools", so adaptive thinking at effort "low" is used, with 4000 more tokens
of room. Prompts, sample (pilot mode, same seed) and parsing are unchanged.
"""
"""RQ2 dimension I2 context dependence, v2 (2026-12-09), Claude Sonnet 5.5, pilot or full run.

Target side, ContextCheck (Yin et al., Findings ACL 2026), App. K.5 "Context Dependency Analyzer": one call per output;
  grounding document = the whole source (documents joined by blank lines); response = every sentence of the output,
  numbered by its target index ([s0], [s1], ...). One added definition line: when the output answers a question or covers
  a topic, it is given first as "[q] Question: ..." / "[q] Topic: ..." and the prompt says this line counts as context;
  the question is part of the context as in Claimify (Metropolitansky & Larson, ACL 2025, Disambiguation stage). The
  line is in every prompt, with or without [q]. Result line: "No" or a list like s1,s2. Outputs without their earlier
  sentences are not sent ("context_incomplete").
Source side, Claimify (ACL 2025), App. N.1.2 Disambiguation prompt (system prompt verbatim, user prompt Question /
  Excerpt / Sentence). One change: the last paragraph asks the model to "print" a heading "followed by your
  step-by-step reasoning" twice; Claude Sonnet, Haiku and Opus 5.5 all refuse that request (stop reason "refusal", tested
  2026-12-09), so those two sentences now ask the model to make the same checks without printing the reasoning; the
  checks, the examples and the output lines are unchanged. Applied to every source-set passage (a prose unit, or a whole turn with its speaker label in
  transcripts, the E2 passages); Question = "None" (the source is not a response to a question); Excerpt = the 5
  preceding passages of the same document ("[...]" first when more precede) and the passage itself (Claimify: p = 5,
  f = 0); one completion (Claimify uses temperature 0 with one completion; the API used here takes no
  temperature setting for Sonnet 5.5, so the default is used). A passage is "clear" when no change is
  needed, "resolved" when changes from the context are needed, "unresolvable" for "Cannot be decontextualized";
  context-dependent = resolved or unresolvable. Per target: share of its source-set passages that are context-dependent.
Prompt caching: the K.5 instructions plus the source (target side) and the Claimify system prompt (source side) are
  marked cacheable; text sent is unchanged. Unparsed replies stay failures.

Usage (project root, ANTHROPIC_API_KEY set):
  envs/main/bin/python scripts/rq2_i2_context_v2_20261209.py OUT_DIR pilot|full [k5|cl|both]
  env USD_CAP = dollars for this run (no new batch once reached; exit code 3); SMOKE=N; DRY=1. Reruns resume.
"""
import ast, csv, hashlib, json, os, random, re, sqlite3, sys, threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT, MODE = Path(sys.argv[1]), sys.argv[2]
TASKS = {"k5": {"k5"}, "cl": {"cl"}, "both": {"k5", "cl"}}[sys.argv[3] if len(sys.argv) > 3 else "both"]
assert MODE in ("pilot", "full")
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path("data/benchmark_v2/natural_20261116.jsonl")
R2 = Path("results/next_stage_20261116T000656/data_r2")
TR = Path("results/source_tracing_v51_20261116_full")
DIMS = Path("results/rq2_dimensions_20261204/dimensions.csv")
MODEL = "claude-opus-5-5"
PRICE = {"in": 4.00, "out": 20.00, "cache_write": 5.00, "cache_read": 0.40}  # $/MTok
THINKING_OFF = {"type": "adaptive"}  # as in the E1/E2 runs: Sonnet 5.5 rejects {"type": "disabled"}
MAX_NEW = {"k5": 8000, "cl": 5500}
SEED, PER_GENRE, P_PREV = 20261209, 25, 5
USD_CAP = float(os.environ.get("USD_CAP", "inf"))

K5 = """You are an expert context dependency analyzer for hallucination detection.
Task:
Decide whether each sentence in a response can be fully inferred from the grounding document alone, or whether it requires previous sentences in the response (context) to be properly understood and verified. Judge only context dependency, not factual correctness.
Key Definitions:
• Context = only the earlier sentences in the response.
• If the response starts with a line marked [q], that line is the question or topic the response answers; it counts as earlier text, so it is context too.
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

CLAIMIFY_SYS = r'''You are an assistant to a fact-checker. You will be given a question, which was asked about a source text (it may be referred to by other names, e.g., a dataset). You will also be given an excerpt from a response to the question. If it contains "[...]", this means that you are NOT seeing all sentences in the response. You will also be given a particular sentence from the response. The text before and after this sentence will be referred to as "the context". Your task is to "decontextualize" the sentence, which means:
1. determine whether it's possible to resolve partial names and undefined acronyms/abbreviations in the sentence using the question and the context; if it is possible, you will make the necessary changes to the sentence
2. determine whether the sentence in isolation contains linguistic ambiguity that has a clear resolution using the question and the context; if it does, you will make the necessary changes to the sentence

Note the following rules:
- "Linguistic ambiguity" refers to the presence of multiple possible meanings in a sentence. Vagueness and generality are NOT linguistic ambiguity. Linguistic ambiguity includes referential and structural ambiguity. Temporal ambiguity is a type of referential ambiguity.
- If it is unclear whether the sentence is directly answering the question, you should NOT count this as linguistic ambiguity. You should NOT add any information to the sentence that assumes a connection to the question.
- If a name is only partially given in the sentence, but the full name is provided in the question or the context, the DecontextualizedSentence must always use the full name. The same rule applies to definitions for acronyms and abbreviations. However, the lack of a full name or a definition for an acronym/abbreviation in the question and the context does NOT count as linguistic ambiguity; in this case, you will just leave the name, acronym, or abbreviation as is.
- Do NOT include any citations in the DecontextualizedSentence.
- Do NOT use any external knowledge beyond what is stated in the question, context, and sentence.

Here are some correct examples that you should pay attention to:
1. Question = "Describe the history of TurboCorp", Context = "John Smith was an early employee who transitioned to management in 2010", Sentence = "At the time, he led the company's operations and finance teams."
    - For referential ambiguity, "At the time", "he", and "the company's" are unclear. A group of readers shown the question and the context would likely reach consensus about the correct interpretation: "At the time" corresponds to 2010, "he" refers to John Smith, and "the company's" refers to TurboCorp.
    - DecontextualizedSentence: In 2010, John Smith led TurboCorp's operations and finance teams.
2. Question = "Who are notable executive figures?", Context = "[...]**Jane Doe**", Sentence = "These notes indicate that her leadership at TurboCorp and MiniMax is accelerating progress in renewable energy and sustainable agriculture."
    - For referential ambiguity, "these notes" and "her" are unclear. A group of readers shown the question and the context would likely fail to reach consensus about the correct interpretation of "these notes", since there is no indication in the question or context. However, they would likely reach consensus about the correct interpretation of "her": Jane Doe.
    - For structural ambiguity, the sentence could be interpreted as: (1) Jane's leadership is accelerating progress in renewable energy and sustainable agriculture at both TurboCorp and MiniMax, (2) Jane's leadership is accelerating progress in renewable energy at TurboCorp and in sustainable agriculture at MiniMax. A group of readers shown the question and the context would likely fail to reach consensus about the correct interpretation of this ambiguity.
    - DecontextualizedSentence: Cannot be decontextualized
3. Question = "Who founded MiniMax?", Context = "None", Sentence = "Executives like John Smith were involved in the early days of MiniMax."
    - For referential ambiguity, "like John Smith" is unclear. A group of readers shown the question and the context would likely reach consensus about the correct interpretation: John Smith is an example of an executive who was involved in the early days of MiniMax.
    - Note that "Involved in" and "the early days" are vague, but they are NOT linguistic ambiguity.
    - DecontextualizedSentence: John Smith is an example of an executive who was involved in the early days of MiniMax.
4. Question = "What advice is given to young entrepreneurs?", Context = "# Ethical Considerations", Sentence = "Sustainable manufacturing, as emphasized by John Smith and Jane Doe, is critical for customer buy-in and long-term success."
    - For structural ambiguity, the sentence could be interpreted as: (1) John Smith and Jane Doe emphasized that sustainable manufacturing is critical for customer buy-in and long-term success, (2) John Smith and Jane Doe emphasized sustainable manufacturing while the claim that sustainable manufacturing is critical for customer buy-in and long-term success is attributable to the writer, not to John Smith and Jane Doe. A group of readers shown the question and the context would likely fail to reach consensus about the correct interpretation of this ambiguity.
    - DecontextualizedSentence: Cannot be decontextualized
5. Question = "What are common strategies for building successful teams?", Context = "One of the most common strategies is creating a diverse team.", Sentence = "Last winter, John Smith highlighted the importance of interdisciplinary discussions and collaborations, which can drive advancements by integrating diverse perspectives from fields such as artificial intelligence, genetic engineering, and statistical machine learning."
    - For referential ambiguity, "Last winter" is unclear. A group of readers shown the question and the context would likely fail to reach consensus about the correct interpretation of this ambiguity, since there is no indication of the time period in the question or context.
    - For structural ambiguity, the sentence could be interpreted as: (1) John Smith highlighted the importance of interdisciplinary discussions and collaborations and that they can drive advancements by integrating diverse perspectives from some example fields, (2) John Smith only highlighted the importance of interdisciplinary discussions and collaborations while the claim that they can drive advancements by integrating diverse perspectives from some example fields is attributable to the writer, not to John Smith. A group of readers shown the question and the context would likely fail to reach consensus about the correct interpretation of this ambiguity.
    - DecontextualizedSentence: Cannot be decontextualized
6. Question = "What opinions are provided on disruptive technologies?", Context = "[...] However, there is a divergence in how to weigh short-term benefits against long-term risks.", Sentence = "These differences are illustrated by the discussion on healthcare: some stress AI's benefits, while others highlight its risks, such as privacy and data security."
    - For referential ambiguity, "These differences" is unclear. A group of readers shown the question and the context would likely reach consensus about the correct interpretation: the differences are with respect to how to weigh short-term benefits against long-term risks.
    - For structural ambiguity, the sentence could be interpreted as: (1) privacy and data security are examples of risks, (2) privacy and data security are examples of both benefits and risks. A group of readers shown the question and the context would likely reach consensus about the correct interpretation: privacy and data security are examples of risks.
    - Note that "Some" and "others" are vague, but they are not linguistic ambiguity.
    - DecontextualizedSentence: The differences in how to weigh short-term benefits against long-term risks are illustrated by the discussion on healthcare. Some experts stress AI's benefits with respect to healthcare. Other experts highlight AI's risks with respect to healthcare, such as privacy and data security.

First, determine whether the Sentence contains any partial names and undefined acronyms/abbreviations. If the full names and definitions are provided in the question or context, the Sentence will be updated accordingly; otherwise, they will be left as is and they will NOT count as linguistic ambiguity. Next, check (1) referential and (2) structural ambiguity (and note that 1. referential ambiguity is NOT equivalent to vague or general language and it includes temporal ambiguity, and 2. structural ambiguity must follow "The sentence could be interpreted as: <insert one or multiple interpretations>"), then consider whether a group of readers shown the question and the context would likely reach consensus or fail to reach consensus about the correct interpretation of the linguistic ambiguity. If they would likely fail to reach consensus, print "DecontextualizedSentence: Cannot be decontextualized"; otherwise, first print "Changes Needed to Decontextualize the Sentence:" followed by a list of all changes needed to ensure the Sentence is fully decontextualized (e.g., replace "executives like John Smith" with "John Smith is an example of an executive who") and includes all full names and definitions for acronyms/abbreviations (only if they were provided in the question and the context), then print "DecontextualizedSentence:" followed by the final sentence (or collection of sentences) that implements all changes.'''
CLAIMIFY_USER = "Question:\n{question}\n\nExcerpt:\n{excerpt}\n\nSentence:\n{sentence}"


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


def parse_cl(t, sentence):
    m = list(re.finditer(r"DecontextualizedSentence\s*:\s*", t))
    if not m:
        return None
    final = t[m[-1].end():].strip()
    if re.match(r"\W*cannot be decontextuali[sz]ed", final, re.I):
        return "unresolvable"
    ch = re.search(r"Changes Needed to Decontextualize the Sentence\s*:(.*?)DecontextualizedSentence", t, re.S | re.I)
    if ch:
        body = ch.group(1).strip().strip("*-• ").strip()
        if not body or re.match(r"(none|no changes|n/?a|nothing)\b", body, re.I):
            return "clear"
        return "resolved"
    norm = lambda s: re.sub(r"\W+", " ", re.sub(r"\[\d+(?:[,\s\d-]*)\]", "", s)).strip().lower()
    return "clear" if norm(final) == norm(sentence) else "resolved"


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

jobs = []  # (task, key, payload, meta); payload = (system, [user blocks]) ; blocks marked cacheable where useful
if "k5" in TASKS:
    for p in parents:
        x0 = by_parent[p][0]
        q = x0["query"] if x0["query"] not in (None, "None", "") else None
        lines = ([f"• [q] {'Question' if x0['query_type'] == 'question' else 'Topic'}: {q}"] if q else []) + \
                [f"• [{lab}] {txt}" for lab, txt in bullets(outputs[p]["output"], r2t[p])]
        head, tail = K5.split("Response: {SENTENCE_BULLETS}")
        block1 = head.replace("{GROUNDING_DOCUMENT}", "\n" + "\n\n".join(x0["sources"]) + "\n")
        block2 = "Response: " + "\n" + "\n".join(lines) + tail
        jobs.append(("k5", p, (None, [block1, block2]), {"parent_id": p, "genre": x0["genre"], "group": x0["source_id"]}))

tgt_passages = {}
if "cl" in TASKS:
    plan, run = sqlite3.connect(TR / "plan.sqlite"), sqlite3.connect(TR / "run.sqlite")
    src_of = dict(plan.execute("select sample_id, source_id from items"))
    want = set(src_targets)
    sset = {sid: json.loads(res).get("source_set", []) for sid, res in run.execute("select sample_id, result from annotations") if sid in want}
    nat_by_id = {x["id"]: x for x in nat}
    seen, units_cache = set(), {}
    for sid in sorted(src_targets, key=lambda s: src_of.get(s, "")):
        x, src = nat_by_id[sid], src_of[sid]
        if src not in units_cache:
            units_cache.clear()
            units = json.loads(plan.execute("select units_json from sources where source_id=?", (src,)).fetchone()[0])
            by_doc = defaultdict(list)
            for u in units:
                by_doc[u["doc"]].append(u)
            units_cache[src] = {d: segments(x["sources"][d], us) for d, us in by_doc.items()}
        ids, keys = set(sset.get(sid, [])), []
        for d, segs in units_cache[src].items():
            texts = [s[0].strip() for s in segs]
            for k, (text, uids) in enumerate(segs):
                if ids & set(uids) and text.strip():
                    key = f"{src}|d{d}|p{k}"
                    keys.append(key)
                    if key not in seen:
                        seen.add(key)
                        prev = [t for t in texts[max(0, k - P_PREV):k] if t]
                        excerpt = ("[...]\n" if k > P_PREV else "") + "\n".join(prev + [text.strip()])
                        user = CLAIMIFY_USER.format(question="None", excerpt=excerpt, sentence=text.strip())
                        jobs.append(("cl", key, (CLAIMIFY_SYS, [user]), {"text": text.strip()}))
        tgt_passages[sid] = keys

# ---------------------------------------------------------------- calls
H = lambda payload: hashlib.sha1(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()
cache_p = OUT / "cache.jsonl"
done = {}


def parse(task, reply, meta):
    return parse_k5(reply) if task == "k5" else parse_cl(reply, meta["text"])


meta_of = {(j[0], j[1]): j[3] for j in jobs}
if cache_p.exists():
    for r in jl(cache_p):
        if (r["task"], r["key"]) in meta_of:
            r["parsed"] = parse(r["task"], r["reply"], meta_of[(r["task"], r["key"])])
            done[(r["task"], r["key"])] = r
pending = [j for j in jobs if (j[0], j[1]) not in done]
if os.environ.get("SMOKE"):
    n = int(os.environ["SMOKE"])
    pending = [j for j in pending if j[0] == "k5"][:n] + [j for j in pending if j[0] == "cl"][:n]
print(json.dumps({"jobs_k5": sum(j[0] == "k5" for j in jobs), "jobs_cl": sum(j[0] == "cl" for j in jobs),
                  "k5_groups": len({j[3].get("group") for j in jobs if j[0] == "k5"}), "pending": len(pending)}), flush=True)
if os.environ.get("DRY"):
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    est = Counter()
    for task, key, (sysp, blocks), meta in pending:
        est[task] += len(enc.encode((sysp or "") + "".join(blocks), disallowed_special=()))
    ex = [j for j in pending if j[0] == "k5"][:1] + [j for j in pending if j[0] == "cl"][:1]
    (OUT / "dry_examples.txt").write_text("\n\n=====\n\n".join(((j[2][0] or "") + "\n-----\n" + "".join(j[2][1])) for j in ex))
    print(json.dumps({"est_input_tokens_uncached": dict(est)}))
    sys.exit(0)


class Sonnet:
    def __init__(self):
        import anthropic
        self.client, self.usd, self.lock = anthropic.Anthropic(max_retries=8), 0.0, threading.Lock()

    def one(self, job):
        task, key, (sysp, blocks), meta = job
        content = [{"type": "text", "text": b} for b in blocks]
        content[0]["cache_control"] = {"type": "ephemeral"}
        kw = dict(model=MODEL, max_tokens=MAX_NEW[task], thinking=THINKING_OFF, messages=[{"role": "user", "content": content}],
                  extra_body={"output_config": {"effort": "low"}})
        if sysp:
            kw["system"] = [{"type": "text", "text": sysp, "cache_control": {"type": "ephemeral"}}]
        r = self.client.messages.create(**kw)
        u = r.usage
        usage = {"in": u.input_tokens, "out": u.output_tokens, "cw": getattr(u, "cache_creation_input_tokens", 0) or 0,
                 "cr": getattr(u, "cache_read_input_tokens", 0) or 0}
        with self.lock:
            self.usd += cost(usage)
        return "".join(b.text for b in r.content if b.type == "text"), usage, r.stop_reason


def cost(u):
    return (u["in"] * PRICE["in"] + u["out"] * PRICE["out"] + u.get("cw", 0) * PRICE["cache_write"] + u.get("cr", 0) * PRICE["cache_read"]) / 1e6


# waves: for the target side, the first output of each source is sent before the others of the same source, so the
# others read the cached source; sources are taken in chunks
waves, k5p = [], [j for j in pending if j[0] == "k5"]
by_group = defaultdict(list)
for j in k5p:
    by_group[j[3]["group"]].append(j)
groups = list(by_group.values())
for c in range(0, len(groups), 48):
    chunk = groups[c:c + 48]
    waves.append([g[0] for g in chunk])
    rest = [j for g in chunk for j in g[1:]]
    if rest:
        waves.append(rest)
clp = [j for j in pending if j[0] == "cl"]
waves += [clp[c:c + 256] for c in range(0, len(clp), 256)]
capped, model, sent = False, (Sonnet() if pending else None), 0
with open(cache_p, "a", encoding="utf-8") as cf, ThreadPoolExecutor(16) as ex:
    for wave in waves:
        if model.usd >= USD_CAP:
            capped = True
            print(f"spend cap ${USD_CAP} reached (${model.usd:.2f}); stopping", flush=True)
            break
        for job, (text, usage, stop) in zip(wave, ex.map(model.one, wave)):
            r = {"task": job[0], "key": job[1], "reply": text, "usage": usage, "stop": stop, "h": H(job[2])}
            cf.write(json.dumps(r, ensure_ascii=False) + "\n"); r["parsed"] = parse(job[0], text, job[3]); done[(job[0], job[1])] = r
        cf.flush()
        sent += len(wave)
        print(f"{sent}/{len(pending)} calls, ${model.usd:.2f}", flush=True)
if capped:
    sys.exit(3)

# ---------------------------------------------------------------- per-target table
cols = ["id", "genre", "faithful", "I2_tgt", "I2_tgt_status", "I2_src_share", "I2_src_passages", "I2_src_failed",
        "I2_src_resolved", "I2_src_unresolvable"]
in_k5 = {j[1] for j in jobs if j[0] == "k5"}
with open(OUT / "i2_context.csv", "w", newline="", encoding="utf-8") as fo:
    w = csv.DictWriter(fo, fieldnames=cols)
    w.writeheader()
    for x in nat:
        sid = x["id"]
        if sid not in common or MODE == "pilot" and x["parent_id"] not in in_k5 and sid not in tgt_passages:
            continue
        row = {"id": sid, "genre": x["genre"], "faithful": int(x["faithful"] in (True, "True"))}
        if "k5" in TASKS:
            if x["parent_id"] in in_k5:
                r = done.get(("k5", x["parent_id"]))
                if r is None or r["parsed"] is None:
                    row["I2_tgt_status"] = "failed"
                else:
                    row["I2_tgt"], row["I2_tgt_status"] = int(idx(sid) in r["parsed"]), "ok"
            elif MODE == "full":
                row["I2_tgt_status"] = "context_incomplete"
        if sid in tgt_passages:
            ps = [done.get(("cl", k)) for k in tgt_passages[sid]]
            ok = [r["parsed"] for r in ps if r is not None and r["parsed"] is not None]
            row.update(I2_src_passages=len(ps), I2_src_failed=len(ps) - len(ok),
                       I2_src_resolved=sum(v == "resolved" for v in ok), I2_src_unresolvable=sum(v == "unresolvable" for v in ok),
                       I2_src_share=(sum(v != "clear" for v in ok) / len(ok)) if ok else None)
        w.writerow(row)
summ = {"mode": MODE, "tasks": sorted(TASKS)}
for t in ("k5", "cl"):
    rs = [r for k, r in done.items() if k[0] == t]
    summ[t] = {"calls": len(rs), "unparsed": sum(r["parsed"] is None for r in rs),
               "max_tokens_stops": sum(r.get("stop") == "max_tokens" for r in rs), "usd": round(sum(cost(r["usage"]) for r in rs), 4)}
summ["cl_labels"] = dict(Counter(r["parsed"] for k, r in done.items() if k[0] == "cl"))
(OUT / "summary.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ))
