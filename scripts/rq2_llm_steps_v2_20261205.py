"""LLM steps for the RQ2 controlled items, v2 (2026-12-05): every prompt follows a published one (user rule).

Tasks
  e1scan      NoLiMa (Modarressi et al., ICML 2025, Sec. 3.1, Fig. 1): the filler is scanned in chunks of 1,000
              characters with an 800-character stride; the model answers from the chunk only, by direct mention or
              strong inference, explains, or writes N/A; 4 shots (2 with an answer, 2 N/A). NoLiMa asks a question;
              here the question is whether the chunk supports or contradicts the target claim. A flagged chunk
              excludes its filler document. Only the largest level of each base item is scanned (smaller levels and
              the 4K position variants use a prefix of the same filler).
  e2rewrite   SAFE (Wei et al., NeurIPS 2024, App. C.1, Table 12) revision prompt: replace vague references with the
              proper entities from the context; must not change or add factual claims; reason step by step, identify
              the subjects and whether they are vague references; answer in a code block. Definition and the
              INFEASIBLE option from Choi et al. (TACL 2021); minimal changes to the structure as in Molecular Facts
              (Findings of EMNLP 2024, Fig. 8). Context = the text before the passage in its document.
  e2entail    Farquhar et al. (Nature 2024) LLM entailment prompt for bidirectional entailment (Kuhn et al.,
              ICLR 2023): asked in both directions, original passage (read in its context) vs rewritten passage;
              the rewrite passes only if both directions are "entailment".
  e2standalone Choi et al. (TACL 2021), condition (1) of the definition: is the rewritten passage interpretable in
              the empty context? A passage that is cannot change meaning when it is moved.
  e2standalone_orig  the same test on the ORIGINAL passage (v3, 2026-12-05: check first, rewrite only failures).
Backends: haiku (Claude Haiku 5.5, API, concurrent requests) and qwen (Qwen3.8-27B, local, batched, thinking off).
Speed-ups for qwen (user decision 2026-12-05, prompts unchanged): for e2entail and e2standalone the answer is read
from the probabilities of the answer words at the first output position (no generated reasoning), as for the Qwen
judges of the main runs; for e1scan Qwen reads one whole filler document per call (documents over 4,000 characters
are cut into 4,000-character chunks with a 3,200 stride) instead of NoLiMa's 1,000-character chunks, which Haiku keeps.
Results are cached per task and backend in OUT_DIR; reruns resume.

2026-12-05 (user): the checks run with Claude Haiku 5.5 and Claude Sonnet 5.5 through the API; Qwen is no longer used.
Usage (project root): python3 scripts/rq2_llm_steps_v2_20261205.py TASK INPUT_JSONL OUT_DIR haiku|sonnet|qwen [LIMIT]
  e1scan INPUT = E1 items; e2rewrite INPUT = rewrite jobs; e2entail/e2standalone INPUT = rewrite results (accepted
  rewrites from e2rewrite, i.e. OUT_DIR/rewrites_haiku.jsonl)
"""
import json, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TASK, INP, OUT, BACKEND = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
LIMIT = int(sys.argv[5]) if len(sys.argv) > 5 else None
OUT.mkdir(parents=True, exist_ok=True)
HAIKU, SONNET, QWEN = "claude-haiku-5-5", "claude-sonnet-5-5", "Qwen/Qwen3.8-27B"
PRICES = {HAIKU: (0.10, 0.50), SONNET: (2.00, 10.00)}  # $/MTok input, output (as in the judge config)
# Sonnet 5.5 rejects thinking={type: disabled} and non-default temperature; between_tools is its thinking-off mode
THINKING_OFF = {HAIKU: {"type": "disabled"}, SONNET: {"type": "between_tools"}}
MAX_NEW = {"e1scan": 400, "e2rewrite": 1500, "e2entail": 600, "e2standalone": 200, "e2standalone_orig": 200}

# ----------------------------------------------------------------------------------------------- prompts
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

E2REWRITE = """Instructions:
1. The following PASSAGE has been taken from the broader context of the given CONTEXT, which is the text that comes right before it in the same document.
2. Modify the PASSAGE by replacing vague references (pronouns, demonstratives such as "this" or "that", definite noun phrases, incomplete names, and omitted words) with the proper entities from the CONTEXT that they are referring to, so that the PASSAGE can be understood on its own.
3. You MUST NOT change any of the factual claims made by the original PASSAGE.
4. You MUST NOT add any additional factual claims to the original PASSAGE. Make minimal changes and keep the original structure and wording of the PASSAGE wherever possible.
5. If the PASSAGE starts with a speaker label such as "Name:", keep that label exactly as it is.
6. If the PASSAGE cannot be made understandable on its own with such minimal changes, output INFEASIBLE.
7. Before giving your revised passage, think step-by-step and show your reasoning. As part of your reasoning, be sure to identify the subjects and other referring expressions in the PASSAGE and determine whether they are vague references. If they are vague references, identify the proper entity that they are referring to and be sure to revise them in the revised passage.
8. After showing your reasoning, provide the revised passage (or INFEASIBLE) and wrap it in a markdown code block.

Example 1:
PASSAGE:
Acorns is a company.
CONTEXT:
Acorns is a financial technology company founded in 2012 that provides micro-investing services.
REVISED PASSAGE:
The subject of the passage "Acorns is a company" is "Acorns". "Acorns" is not a pronoun and does not reference an unknown entity, so it is not a vague reference. Thus, the revised passage is:
```
Acorns is a company.
```

Example 2:
PASSAGE:
He teaches courses on deep learning.
CONTEXT:
Quoc Le is a computer scientist known for his work on neural networks at Google.
REVISED PASSAGE:
The subject of the passage is "He". "He" is a pronoun; from the CONTEXT, "He" refers to Quoc Le. Thus, the revised passage is:
```
Quoc Le teaches courses on deep learning.
```

Example 3:
PASSAGE:
Councillor Ruiz: I second that.
CONTEXT:
Chair: The next item is the proposal to extend the bus lane on Main Street. Councillor Park: I move that we approve the extension.
REVISED PASSAGE:
The passage has the speaker label "Councillor Ruiz:", which is kept. "that" is a demonstrative; from the CONTEXT it refers to Councillor Park's motion to approve the extension of the bus lane on Main Street. Thus, the revised passage is:
```
Councillor Ruiz: I second Councillor Park's motion to approve the extension of the bus lane on Main Street.
```

Your Task:
PASSAGE:
{passage}
CONTEXT:
{context}
REVISED PASSAGE:"""

E2ENTAIL = """We are evaluating whether a rewritten passage keeps the meaning of an original passage. The original passage is to be read in the context of the text that comes before it in its document.
Context of the original passage: {context}
Here are two passages:
Passage 1: {a}
Passage 2: {b}
Does Passage 1 semantically entail Passage 2? Respond with entailment, contradiction, or neutral."""

E2STANDALONE = """Below is a passage taken from a document. Decide whether it is interpretable in the empty context, in the sense of Choi et al. (2021): with no surrounding text, the referent of every pronoun, demonstrative ("this", "that", "there") and definite noun phrase in the passage can be identified, and no word refers back to something only the missing text would say. A proper name (for example a person's name or a speaker label) counts as identified even if the reader does not know who that person is. The reader does not need to know the wider situation, the reason for the statement, or what happens before or after it.
Passage: {passage}
Respond with YES if the passage is interpretable in the empty context, or NO if it is not, followed by a one-sentence reason."""


# ----------------------------------------------------------------------------------------------- jobs
def chunks(text, size=1000, stride=800):
    out, i = [], 0
    while True:
        out.append(text[i:i + size])
        if i + size >= len(text):
            return out
        i += stride


def jobs():
    rows = [json.loads(l) for l in open(INP, encoding="utf-8")]
    if TASK == "e1scan":
        top = {}
        for y in rows:
            e = y["e1"]
            if e["level"] != "orig" and e["position"] == "start":
                if e["base_id"] not in top or e["level"] > top[e["base_id"]]["e1"]["level"]:
                    top[e["base_id"]] = y
        for bid, y in sorted(top.items()):
            n_orig = len(y["sources"]) - y["e1"]["filler_docs"]
            size, stride = (4000, 3200) if BACKEND == "qwen" else (1000, 800)
            for d, doc in enumerate(y["sources"][n_orig:]):
                for c, ch in enumerate(chunks(doc, size, stride)):
                    yield f"{bid}|d{d}|c{c}", E1SCAN.format(chunk=ch, claim=y["summary"]), \
                        {"base_id": bid, "key": y["e1"]["filler_keys"][d]}
    elif TASK == "e2rewrite":
        for r in rows:
            yield r["job_id"], E2REWRITE.format(passage=r["text"], context=r["context"] or "(none)"), {"job_id": r["job_id"]}
    elif TASK == "e2entail":
        for r in rows:
            if r.get("rewritten") is None:
                continue
            yield r["job_id"] + "|fwd", E2ENTAIL.format(context=r["context"] or "(none)", a=r["text"], b=r["rewritten"]), {"job_id": r["job_id"]}
            yield r["job_id"] + "|bwd", E2ENTAIL.format(context=r["context"] or "(none)", a=r["rewritten"], b=r["text"]), {"job_id": r["job_id"]}
    elif TASK == "e2standalone":
        for r in rows:
            if r.get("rewritten") is not None:
                yield r["job_id"], E2STANDALONE.format(passage=r["rewritten"]), {"job_id": r["job_id"]}
    elif TASK == "e2standalone_orig":
        for r in rows:
            yield r["job_id"], E2STANDALONE.format(passage=r["text"]), {"job_id": r["job_id"]}


# ----------------------------------------------------------------------------------------------- backends
class Claude:
    def __init__(self, model):
        import threading
        import anthropic
        self.model, self.client, self.usd = model, anthropic.Anthropic(max_retries=8), 0.0
        self.lock = threading.Lock()

    def one(self, prompt):
        r = self.client.messages.create(model=self.model, max_tokens=MAX_NEW[TASK], thinking=THINKING_OFF[self.model],
                                        messages=[{"role": "user", "content": prompt}])
        pin, pout = PRICES[self.model]
        with self.lock:
            self.usd += (r.usage.input_tokens * pin + r.usage.output_tokens * pout) / 1e6
        return "".join(b.text for b in r.content if b.type == "text"), {"in": r.usage.input_tokens, "out": r.usage.output_tokens}

    def batch(self, prompts):
        with ThreadPoolExecutor(16) as ex:
            return list(ex.map(self.one, prompts))


class Qwen:
    def __init__(self):
        sys.path.insert(0, "src")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from svb.common import model_dir
        path = model_dir(QWEN)
        self.torch, self.tok = torch, AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                                          attn_implementation="flash_attention_2").cuda().eval()
        self.usd = 0.0

    LABELS = {"e2entail": ["entailment", "contradiction", "neutral"], "e2standalone": ["YES", "NO"]}

    def score(self, prompts, max_batch_tokens=65536, max_batch=64):
        """answer read from the first output position: the label whose first token (any casing, with or without a
        leading space) has the highest probability; returns (label, usage with the label probabilities)"""
        labels = self.LABELS[TASK]
        first = {}
        for lab in labels:
            ids = set()
            for v in {lab, lab.lower(), lab.capitalize(), lab.upper()}:
                for pre in ("", " "):
                    t = self.tok(pre + v, add_special_tokens=False).input_ids
                    if t:
                        ids.add(t[0])
            first[lab] = sorted(ids)
        clash = set.intersection(*[set(v) for v in first.values()])
        assert not clash, f"label first tokens overlap: {clash}"
        texts = [self.tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False) for q in prompts]
        enc = [self.tok(t).input_ids for t in texts]
        order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
        out, i = [None] * len(enc), 0
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        while i < len(order):
            j = i + 1
            while j < len(order) and j - i < max_batch and len(enc[order[j]]) * (j - i + 1) <= max_batch_tokens:
                j += 1
            idx = order[i:j]
            L = max(len(enc[k]) for k in idx)
            ids = self.torch.tensor([[pad] * (L - len(enc[k])) + enc[k] for k in idx]).cuda()
            mask = self.torch.tensor([[0] * (L - len(enc[k])) + [1] * len(enc[k]) for k in idx]).cuda()
            with self.torch.no_grad():
                logp = self.model(input_ids=ids, attention_mask=mask).logits[:, -1, :].float().log_softmax(-1)
            for r, k in enumerate(idx):
                sc = {lab: float(logp[r, first[lab]].logsumexp(0)) for lab in labels}
                best = max(sc, key=sc.get)
                out[k] = (best, {"in": len(enc[k]), "out": 0, "label_logprob": sc})
            i = j
        return out

    def batch(self, prompts, max_batch_tokens=65536, max_batch=96):
        if TASK in self.LABELS:
            return self.score(prompts)
        texts = [self.tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False) for q in prompts]
        enc = [self.tok(t).input_ids for t in texts]
        order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
        out, i = [None] * len(enc), 0
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        while i < len(order):
            j = i + 1
            while j < len(order) and j - i < max_batch and len(enc[order[j]]) * (j - i + 1) <= max_batch_tokens:
                j += 1
            idx = order[i:j]
            L = max(len(enc[k]) for k in idx)
            ids = self.torch.tensor([[pad] * (L - len(enc[k])) + enc[k] for k in idx]).cuda()
            mask = self.torch.tensor([[0] * (L - len(enc[k])) + [1] * len(enc[k]) for k in idx]).cuda()
            with self.torch.no_grad():
                g = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=MAX_NEW[TASK],
                                        do_sample=False, pad_token_id=pad)
            for r, k in enumerate(idx):
                gen = g[r, L:]
                out[k] = (self.tok.decode(gen, skip_special_tokens=True), {"in": len(enc[k]), "out": int((gen != pad).sum())})
            i = j
        return out


# ----------------------------------------------------------------------------------------------- parsing
def parse(text):
    t = text.strip()
    if TASK == "e1scan":
        m = re.search(r"Answer:\s*(supports|contradicts)", t, re.I)
        if m:
            return {"flag": True, "answer": m.group(1).lower()}
        return {"flag": False} if re.search(r"N/?A", t) else None
    if TASK == "e2rewrite":
        blocks = re.findall(r"```(?:\w+)?\n?(.*?)```", t, re.S)
        if not blocks:
            last = t.splitlines()[-1].strip().strip("*`. ") if t else ""
            return {"rewritten": None, "infeasible": True} if last.upper() == "INFEASIBLE" else None
        b = blocks[-1].strip()
        return {"rewritten": None, "infeasible": True} if b.upper().startswith("INFEASIBLE") else {"rewritten": b, "infeasible": False}
    if TASK == "e2entail":
        m = re.match(r"\W*(entailment|contradiction|neutral)\b", t, re.I)  # answer first ...
        ms = re.findall(r"\b(entailment|contradiction|neutral)\b", t, re.I)  # ... else the last one (reasoned)
        return {"label": (m.group(1) if m else ms[-1]).lower()} if (m or ms) else None
    if TASK in ("e2standalone", "e2standalone_orig"):
        m = re.match(r"\W*(YES|NO)\b", t, re.I)
        ms = re.findall(r"\b(YES|NO)\b", t)
        return {"standalone": (m.group(1) if m else ms[-1]).upper() == "YES"} if (m or ms) else None


# ----------------------------------------------------------------------------------------------- run
cache_path = OUT / f"cache_{TASK}_{BACKEND}.jsonl"
done = {}
if cache_path.exists():
    for l in open(cache_path):
        r = json.loads(l)
        r["parsed"] = parse(r["reply"])  # re-parse with the current parser
        if r["parsed"] is not None:  # unparsed replies (e.g. cut off) are asked again
            done[r["key"]] = r
pending = [j for n, j in enumerate(jobs()) if (LIMIT is None or n < LIMIT) and j[0] not in done]
model = None
with open(cache_path, "a") as cf:
    CHUNK = 512
    for c in range(0, len(pending), CHUNK):
        model = model or ({"haiku": lambda: Claude(HAIKU), "sonnet": lambda: Claude(SONNET)}.get(BACKEND, Qwen))()
        part = pending[c:c + CHUNK]
        for (key, prompt, meta), (text, usage) in zip(part, model.batch([q for _, q, _ in part])):
            r = {"key": key, "meta": meta, "reply": text, "parsed": parse(text), "usage": usage}
            cf.write(json.dumps(r, ensure_ascii=False) + "\n")
            done[key] = r
        cf.flush()
        print(f"{TASK} {BACKEND} {min(c + CHUNK, len(pending))}/{len(pending)}", flush=True)

# ----------------------------------------------------------------------------------------------- summaries
summ = {"task": TASK, "backend": BACKEND, "calls": len(done), "unparsed": sum(r["parsed"] is None for r in done.values()),
        "usd_this_run": round(getattr(model, "usd", 0.0), 4) if model else 0.0}
if TASK == "e1scan":
    excl = {}
    for r in done.values():
        if r["parsed"] is None or r["parsed"]["flag"]:  # unparsed counts as flagged (conservative)
            excl[(r["meta"]["base_id"], *r["meta"]["key"])] = 1
    with open(OUT / f"exclude_{BACKEND}.jsonl", "w") as f:
        for b, s, d in sorted(excl):
            f.write(json.dumps({"base_id": b, "source_id": s, "doc": d}) + "\n")
    summ.update(flagged_chunks=sum(1 for r in done.values() if r["parsed"] is None or r["parsed"]["flag"]),
                excluded_docs=len(excl), flagged_bases=len({k[0] for k in excl}))
elif TASK == "e2rewrite":
    rows = {json.loads(l)["job_id"]: json.loads(l) for l in open(INP, encoding="utf-8")}
    with open(OUT / f"rewrites_{BACKEND}.jsonl", "w", encoding="utf-8") as f:
        for jid, r in rows.items():
            p = done.get(jid, {}).get("parsed")
            f.write(json.dumps({**r, "rewritten": p["rewritten"] if p else None,
                                "infeasible": bool(p and p["infeasible"]), "unparsed": p is None}, ensure_ascii=False) + "\n")
    summ.update(infeasible=sum(1 for r in done.values() if r["parsed"] and r["parsed"]["infeasible"]),
                unchanged=sum(1 for jid, r in done.items() if r["parsed"] and r["parsed"]["rewritten"] == rows.get(jid, {}).get("text")))
elif TASK == "e2entail":
    by = {}
    for r in done.values():
        by.setdefault(r["meta"]["job_id"], []).append(r["parsed"] and r["parsed"]["label"])
    ok = {j for j, v in by.items() if len(v) == 2 and all(x == "entailment" for x in v)}
    (OUT / f"pass_e2entail_{BACKEND}.json").write_text(json.dumps(sorted(ok)))
    summ.update(jobs=len(by), passed=len(ok))
elif TASK in ("e2standalone", "e2standalone_orig"):
    ok = {r["meta"]["job_id"] for r in done.values() if r["parsed"] and r["parsed"]["standalone"]}
    (OUT / f"pass_{TASK}_{BACKEND}.json").write_text(json.dumps(sorted(ok)))
    summ.update(jobs=len(done), passed=len(ok))
(OUT / f"summary_{TASK}_{BACKEND}.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ))
