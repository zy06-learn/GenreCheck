"""LLM checks for the RQ2 controlled items (2026-12-04, user rule: every edited item is checked before verifiers run).

The checker never sees the human label and never judges the target against the whole edited source (that would be
a verification and circular); it only checks what the edit could have broken:
  e1  filler check: does any filler document support, contradict or mention the specific facts of the target?
      One call per base item and position on the largest level (the filler of smaller levels is its prefix).
      Flagged documents are written as an exclusion list for rq2_build_e1 (rebuild, then check again).
  e2  move check: for each moved segment, its neighbours before and after the move; does it keep its meaning
      (speaker, referents, what it answers)? A variant fails if any moved segment fails.
Backends: "haiku" (Claude Haiku 5.5, API; key from ANTHROPIC_API_KEY) and "qwen" (Qwen3.8-27B, local, thinking off).
Results are cached per (backend, check, item) in OUT_DIR/cache.jsonl, so reruns resume.

Usage (project root):
  python3 scripts/rq2_llm_check_20261204.py e1|e2 ITEMS_JSONL OUT_DIR haiku|qwen [LIMIT]
"""
import json, re, sys
from pathlib import Path

KIND, ITEMS, OUT, BACKEND = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
LIMIT = int(sys.argv[5]) if len(sys.argv) > 5 else None
OUT.mkdir(parents=True, exist_ok=True)
HAIKU, QWEN = "claude-haiku-5-5", "Qwen/Qwen3.8-27B"
PRICE = (0.10, 0.50)  # Haiku 5.5 $/MTok input, output (<=100K prompt), as in the judge config

E1_PROMPT = """You check filler text for a controlled experiment. Below is a SENTENCE and several numbered DOCUMENTS.
The documents were taken from unrelated sources and must not bear on the sentence.

For each document, decide whether it contains anything that supports, contradicts, or mentions the specific people,
places, organizations, events, numbers or facts stated in the sentence. Generic topical similarity (for example two
different conversations about food) does not count; only content about the same specific facts counts.

Reply with JSON only: {{"related_documents": [list of document numbers, empty if none], "reason": "short"}}

SENTENCE:
{target}

DOCUMENTS:
{docs}"""

E2_PROMPT = """You check a text edit for a controlled experiment. A passage was moved to a new place in its document.
Below is the passage with its neighbours before the move and after the move.

Decide whether the passage still means the same thing in its new place: the same speaker, the same people or things
referred to by pronouns and other references, and the same question or statement it responds to. Ignore that the
new order may read less smoothly; only a change of meaning counts.

Reply with JSON only: {{"same_meaning": true or false, "reason": "short"}}

BEFORE THE MOVE
previous: {op}
PASSAGE: {text}
next: {on}

AFTER THE MOVE
previous: {np}
PASSAGE: {text}
next: {nn}"""


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


class Haiku:
    def __init__(self):
        import anthropic
        self.client, self.usd = anthropic.Anthropic(max_retries=8), 0.0

    def __call__(self, prompt):
        r = self.client.messages.create(model=HAIKU, max_tokens=300, thinking={"type": "disabled"},
                                        messages=[{"role": "user", "content": prompt}])
        self.usd += (r.usage.input_tokens * PRICE[0] + r.usage.output_tokens * PRICE[1]) / 1e6
        return "".join(b.text for b in r.content if b.type == "text"), {"in": r.usage.input_tokens,
                                                                        "out": r.usage.output_tokens}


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

    def __call__(self, prompt):
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        ids = self.tok(text, return_tensors="pt").input_ids.cuda()
        with self.torch.no_grad():
            g = self.model.generate(input_ids=ids, attention_mask=self.torch.ones_like(ids), max_new_tokens=300,
                                    do_sample=False, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True), {"in": ids.shape[1],
                                                                                 "out": g.shape[1] - ids.shape[1]}

    def batch(self, prompts, max_batch_tokens=65536, max_batch=32):
        """greedy generation for many prompts at once (decoding is memory-bound, so batching is much faster);
        prompts are grouped by length, left-padded; same prompts and decoding settings as __call__"""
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
                g = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=300, do_sample=False,
                                        pad_token_id=pad)
            for r, k in enumerate(idx):
                gen = g[r, L:]
                n = int((gen != pad).sum())
                out[k] = (self.tok.decode(gen, skip_special_tokens=True), {"in": len(enc[k]), "out": n})
            i = j
        return out


def jobs():
    items = [json.loads(l) for l in open(ITEMS, encoding="utf-8")]
    if KIND == "e1":
        top = {}
        for y in items:
            e = y["e1"]
            if e["level"] == "orig":
                continue
            k = (e["base_id"], e["position"])
            if k not in top or e["level"] > top[k]["e1"]["level"]:
                top[k] = y
        for (bid, pos), y in sorted(top.items()):
            n_orig = len(y["sources"]) - y["e1"]["filler_docs"]
            if pos == "start":
                fill = y["sources"][n_orig:]
            else:
                continue  # middle/end (4K) use a prefix of the start filler of the largest level, checked there
            docs = "\n\n".join(f"[{i + 1}] {d}" for i, d in enumerate(fill))
            yield f"{bid}|{pos}", E1_PROMPT.format(target=y["summary"], docs=docs), {"base_id": bid,
                                                                                    "keys": y["e1"]["filler_keys"]}
    else:
        for y in items:
            for j, c in enumerate(y["e2"].get("moved_context", [])):
                yield f"{y['id']}|{j}", E2_PROMPT.format(op=c["orig_prev"], on=c["orig_next"], text=c["text"],
                                                         np=c["new_prev"], nn=c["new_next"]), {"variant": y["id"]}


cache_path = OUT / f"cache_{KIND}_{BACKEND}.jsonl"
done = {}
if cache_path.exists():
    for l in open(cache_path):
        r = json.loads(l)
        done[r["key"]] = r
model = None
pending = [j for n, j in enumerate(jobs()) if (LIMIT is None or n < LIMIT) and j[0] not in done]
with open(cache_path, "a") as cf:
    if BACKEND == "qwen" and pending:
        model = Qwen()
        CHUNK = 256  # write to the cache every CHUNK prompts, so an interruption loses little
        for c in range(0, len(pending), CHUNK):
            part = pending[c:c + CHUNK]
            for (key, prompt, meta), (text, usage) in zip(part, model.batch([q for _, q, _ in part])):
                r = {"key": key, "meta": meta, "reply": text, "parsed": parse(text), "usage": usage}
                cf.write(json.dumps(r, ensure_ascii=False) + "\n")
                done[key] = r
            cf.flush()
            print(f"{min(c + CHUNK, len(pending))}/{len(pending)}", flush=True)
    for key, prompt, meta in (pending if BACKEND == "haiku" else []):
        model = model or Haiku()
        text, usage = model(prompt)
        r = {"key": key, "meta": meta, "reply": text, "parsed": parse(text), "usage": usage}
        cf.write(json.dumps(r, ensure_ascii=False) + "\n"); cf.flush()
        done[key] = r

# summarise
flags, excl, unparsed = [], [], 0
for key, r in done.items():
    p = r["parsed"]
    if p is None:
        unparsed += 1
        flags.append(key)
        continue
    if KIND == "e1":
        bad = [int(i) for i in p.get("related_documents", []) if str(i).isdigit()]
        if bad:
            flags.append(key)
            for i in bad:
                if 1 <= i <= len(r["meta"]["keys"]):
                    sid, doc = r["meta"]["keys"][i - 1]
                    excl.append({"base_id": r["meta"]["base_id"], "source_id": sid, "doc": doc})
    elif p.get("same_meaning") is not True:
        flags.append(key)
if KIND == "e1":
    with open(OUT / f"exclude_{BACKEND}.jsonl", "w") as f:
        for e in excl:
            f.write(json.dumps(e) + "\n")
summ = {"kind": KIND, "backend": BACKEND, "checked": len(done), "flagged": len(flags), "unparsed": unparsed,
        "excluded_filler_docs": len(excl) if KIND == "e1" else None,
        "usd_this_run": round(getattr(model, "usd", 0.0), 4) if model else 0.0}
(OUT / f"summary_{KIND}_{BACKEND}.json").write_text(json.dumps({**summ, "flagged_keys": flags}, indent=1))
print(json.dumps(summ))
