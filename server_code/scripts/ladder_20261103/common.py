"""Shared helpers for the redundancy-ladder pilot: segmentation, judge prompts, Haiku and Gemma callers."""
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/ladder_20261103"
HAIKU = "claude-haiku-5-5"
HAIKU_PRICE = (0.10, 0.50)  # $/MTok input, output (<=100K prompt)
GEMMA = ROOT / "models/prepared/google__gemma-4-12B-it/707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def segment_source(text):
    """Canonical source segmentation: newline blocks, NLTK punkt inside each block. Returns [(start, end, text)]
    with offsets into `text`; whitespace-only pieces are dropped."""
    from nltk.tokenize import PunktTokenizer
    punkt = PunktTokenizer("english")
    out, pos = [], 0
    for block in text.split("\n"):
        if block.strip():
            for s, e in punkt.span_tokenize(block):
                if block[s:e].strip():
                    out.append((pos + s, pos + e, block[s:e]))
        pos += len(block) + 1
    return out


# ------------------------------------------------------------------ evidence labelling prompt
LABEL_PROMPT = """You are checking a summary against its source document. The document and the summary are split into numbered sentences.

For EACH summary sentence:
1. Decide its verdict:
   - SUPPORTED: every piece of information in it can be verified from the document.
   - CONTRADICTED: the document states something incompatible with it.
   - NOT_MENTIONED: some information in it cannot be found in the document (and is not contradicted).
2. List evidence (document sentence numbers):
   - SUPPORTED: the SMALLEST set of document sentences that together verify the WHOLE summary sentence. Include every sentence needed (e.g. one for a name, another for a number); do not include sentences that are not needed.
   - CONTRADICTED: the smallest set of document sentences that show the contradiction.
   - NOT_MENTIONED: up to 2 document sentences most related to the unverifiable content.

Document:
{doc}

Summary:
{summ}

Answer with JSON only, no other text:
{{"sentences": [{{"id": <summary sentence number>, "verdict": "SUPPORTED|CONTRADICTED|NOT_MENTIONED", "evidence": [<document sentence numbers>]}}, ...]}}"""


def label_prompt(doc_sents, summ_sents):
    doc = "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(doc_sents))
    summ = "\n".join(f"[{j + 1}] {s}" for j, s in enumerate(summ_sents))
    return LABEL_PROMPT.format(doc=doc, summ=summ)


def parse_json(text):
    """First {...} object in the text (models sometimes wrap JSON in a code fence)."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


# ------------------------------------------------------------------ Claude Haiku (API)
class Haiku:
    def __init__(self, max_usd, max_workers=8):
        import anthropic
        if not os.environ.get("ANTHROPIC_API_KEY"):
            env = Path.home() / ".config/svb/anthropic.env"
            for line in env.read_text().splitlines():
                line = line.strip().removeprefix("export ").strip()
                if line.startswith("ANTHROPIC_API_KEY="):
                    os.environ["ANTHROPIC_API_KEY"] = line.split("=", 1)[1].strip().strip("'\"")
        self.client = anthropic.Anthropic(max_retries=8)
        self.anthropic = anthropic
        self.max_usd, self.max_workers = max_usd, max_workers
        self.spent, self.lock = 0.0, threading.Lock()

    def one(self, prompt, max_tokens):
        with self.lock:
            if self.spent >= self.max_usd:
                return {"text": None, "error": f"budget cap ${self.max_usd} reached"}
        try:
            resp = self.client.messages.create(model=HAIKU, max_tokens=max_tokens, thinking={"type": "disabled"},
                                               messages=[{"role": "user", "content": prompt}])
        except (self.anthropic.APIStatusError, self.anthropic.APIConnectionError) as e:
            return {"text": None, "error": f"{type(e).__name__}: {e}"[:300]}
        u = resp.usage
        usd = (u.input_tokens * HAIKU_PRICE[0] + u.output_tokens * HAIKU_PRICE[1]) / 1e6
        with self.lock:
            self.spent += usd
        return {"text": "".join(b.text for b in resp.content if b.type == "text"), "usd": usd,
                "input_tokens": u.input_tokens, "output_tokens": u.output_tokens, "stop_reason": resp.stop_reason}

    def many(self, prompts, max_tokens):
        with ThreadPoolExecutor(self.max_workers) as ex:
            return list(ex.map(lambda p: self.one(p, max_tokens), prompts))


# ------------------------------------------------------------------ Gemma-4-12B-it (local, greedy)
class Gemma:
    def __init__(self, batch_size=4):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(GEMMA)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(GEMMA, dtype=torch.bfloat16).cuda().eval()
        self.batch_size = batch_size

    def many(self, prompts, max_tokens):
        out = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for k in range(0, len(order), self.batch_size):
            idx = order[k:k + self.batch_size]
            chats = [self.tok.apply_chat_template([{"role": "user", "content": prompts[i]}], tokenize=False,
                                                  add_generation_prompt=True) for i in idx]
            enc = self.tok(chats, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with self.torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=False)
            for i, g in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
                out[i] = {"text": self.tok.decode(g, skip_special_tokens=True),
                          "input_tokens": int(enc["attention_mask"][0].shape[0])}
            print(f"gemma {min(k + self.batch_size, len(order))}/{len(order)}", flush=True)
        return out
