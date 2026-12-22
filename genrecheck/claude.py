"""Cached calls to Claude for the annotation, dimension and edit steps (key from ANTHROPIC_API_KEY).

Replies are stored in a jsonl file under the hash of their prompt, so identical prompts are sent once and an
interrupted run continues where it stopped. The run stops when it has spent `max_usd`.
"""
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from genrecheck.common import read_jsonl

SONNET = "claude-sonnet-5-5"
PRICE = {"input_tokens": 2.00, "output_tokens": 10.00, "cache_creation_input_tokens": 2.50,
         "cache_read_input_tokens": 0.20}  # USD per million tokens
THINKING_OFF = {"type": "between_tools"}  # the setting that turns thinking off for Sonnet 5.5


def prompt_hash(system, blocks):
    return hashlib.sha1(json.dumps([system, blocks], ensure_ascii=False).encode("utf-8")).hexdigest()


class CachedClaude:
    def __init__(self, cache, max_usd, model=SONNET, price=PRICE, thinking=THINKING_OFF):
        self.model, self.price, self.settings = model, price, {"thinking": thinking} if thinking else {}
        self.path, self.max_usd, self.usd, self.lock, self.client = Path(cache), max_usd, 0.0, threading.Lock(), None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.replies = {r["prompt"]: r["reply"] for r in read_jsonl(self.path)} if self.path.exists() else {}

    def _call(self, system, blocks, max_tokens, cache_prompt):
        content = [{"type": "text", "text": b} for b in blocks]
        mark = {"cache_control": {"type": "ephemeral"}} if cache_prompt else {}
        content[0].update(mark)
        extra = {"system": [{"type": "text", "text": system, **mark}]} if system else {}
        r = self.client.messages.create(model=self.model, max_tokens=max_tokens, **self.settings, **extra,
                                        messages=[{"role": "user", "content": content}])
        with self.lock:
            self.usd += sum((getattr(r.usage, k, 0) or 0) * p for k, p in self.price.items()) / 1e6
        return "".join(b.text for b in r.content if b.type == "text")

    def ask(self, prompts, max_tokens, cache_prompt=False, batch=256):
        """prompts: [(system or None, [text block, ...])]; returns the replies in the same order. With cache_prompt,
        the system prompt and the first block are marked for prompt caching."""
        keys = [prompt_hash(s, b) for s, b in prompts]
        todo = list({k: p for k, p in zip(keys, prompts) if k not in self.replies}.items())
        if todo and self.client is None:
            import anthropic
            self.client = anthropic.Anthropic(max_retries=8)
        with open(self.path, "a", encoding="utf-8") as f, ThreadPoolExecutor(16) as pool:
            for i in range(0, len(todo), batch):
                if self.usd >= self.max_usd:
                    sys.exit(f"spending limit of ${self.max_usd} reached; run the same command again to continue")
                part = todo[i:i + batch]
                for (k, _), reply in zip(part, pool.map(lambda t: self._call(*t[1], max_tokens, cache_prompt), part)):
                    self.replies[k] = reply
                    f.write(json.dumps({"prompt": k, "reply": reply}, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{i + len(part)}/{len(todo)} calls, ${self.usd:.2f}", flush=True)
        return [self.replies[k] for k in keys]
