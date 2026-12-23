"""Source annotation: which source sentences does the information of each target come from? (Claude Haiku 5.5)

  python -m genrecheck.annotation.trace --data data/benchmark/natural.jsonl --units data/benchmark/units.jsonl \
      --out data/benchmark/annotation.jsonl --max-usd 60

Per target
  1. split     the target into atomic facts; a target without facts has no checkable content
  2. find      for every fact, every source sentence that states, restates, paraphrases, implies or contradicts any of
               its information, with a quote, the relation, and whether it carries the whole fact (full) or some of it
  3. omission  the same source again with the listed sentences shown, for the ones that were missed
The source set of a target is the union of the sentences of all its facts. A sentence counts only when its quote is
found in it, or in exactly one other sentence of the source. Labels are never shown to the model.

Requests go through the Message Batches API. Replies are stored under the hash of their request, so an interrupted run
continues where it stopped.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

from genrecheck.annotation import prompts as P
from genrecheck.common import load_units, read_jsonl

# model -> USD per million input and output tokens in a batch, and the setting that turns thinking off
MODELS = {"claude-haiku-5-5": ((0.05, 0.25), {"type": "disabled"}),
          "claude-sonnet-5-5": ((1.00, 5.00), {"type": "between_tools"})}
MAX_TOKENS = {"split": 2000, "find": 8000, "omission": 4000}
MAX_FACTS, MAX_UNITS_PER_FACT = 40, 40
WINDOW_BYTES = 120_000  # longer sources are read in windows that share two sentences
CHUNK = 4000  # targets that go through the three steps together
SHARD_REQUESTS, SHARD_BYTES, MAX_INFLIGHT, POLL_SECONDS = 2000, 35 * 1024 * 1024, 16, 45


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


# ------------------------------------------------------------------------------------------ prompts
def display(unit):
    return {k: unit[k] for k in ("id", "doc", "turn", "speaker", "text")}


def size(units):
    return len(encode([display(u) for u in units]).encode())


def windows(units):
    if size(units) <= WINDOW_BYTES:
        return [units]
    out, chunk, used = [], [], 2
    for u in units:
        cost = size([u])
        if cost > WINDOW_BYTES - 2:
            raise ValueError(f"source sentence {u['id']} is longer than a window")
        if chunk and used + cost > WINDOW_BYTES:
            out.append(chunk)
            chunk = chunk[-2:]
            while chunk and size(chunk) + cost > WINDOW_BYTES:
                chunk = chunk[1:]
            used = size(chunk)
        chunk = chunk + [u]
        used += cost
    return out + [chunk]


def request(stage, prompt, payload, model):
    kind = stage.split("/")[0]
    return stage, {"model": model, "system": P.SYSTEM, "max_tokens": MAX_TOKENS[kind], "thinking": MODELS[model][1],
                   "messages": [{"role": "user", "content": f"{prompt}\n{encode(payload)}"}],
                   "output_config": {"format": {"type": "json_schema", "schema": P.SCHEMAS[kind]}}}


# ------------------------------------------------------------------------------------------ replies
def reply_object(text):
    """the first JSON object of a reply"""
    decoder = json.JSONDecoder()
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        try:
            value, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return {}


def parse_split(text):
    facts = reply_object(text).get("facts")
    if not isinstance(facts, list) or len(facts) > MAX_FACTS:
        return None
    if not all(isinstance(f, dict) and isinstance(f.get("text"), str) and f["text"].strip() for f in facts):
        return None
    return [f["text"].strip() for f in facts]


def parse_facts(text, n):
    """fact number -> its entry"""
    entries = reply_object(text).get("facts")
    if not isinstance(entries, list):
        return None
    out = {}
    for e in entries:
        if isinstance(e, dict) and type(e.get("fact")) is int and 1 <= e["fact"] <= n:
            out.setdefault(e["fact"], e)
    return out


def contains(unit, quote):
    """the words of the quote stand in the sentence in this order; case, spacing and punctuation may differ"""
    return re.search(r"\W+".join(map(re.escape, re.findall(r"\w+", quote))), unit["text"], re.IGNORECASE) is not None


def locate(claimed, quote, window):
    """id of the sentence that holds the quote: the claimed one, else the only one in the window. A quote with an
    ellipsis is matched by its pieces, and one that runs over a sentence end by its longest matching beginning."""
    if not isinstance(quote, str) or not re.findall(r"\w+", quote):
        return None
    if claimed in window and contains(window[claimed], quote):
        return claimed
    pieces = [p for p in re.split(r"\.\.\.|\u2026", quote) if len(re.findall(r"\w+", p)) >= 3] or [quote]
    pieces.sort(key=lambda p: -len(re.findall(r"\w+", p)))
    words = re.findall(r"\w+", pieces[0])
    for piece in pieces + [" ".join(words[:k]) for k in range(len(words) - 1, 3, -1)]:
        if claimed in window and contains(window[claimed], piece):
            return claimed
        hits = [i for i, u in window.items() if contains(u, piece)]
        if hits:
            return hits[0] if len(hits) == 1 else None
    return None


def parse_units(entry, window, original):
    """source sentence id -> record, for one fact"""
    found = {}
    units = entry.get("units")
    for u in (units if isinstance(units, list) else [])[:MAX_UNITS_PER_FACT]:
        if (not isinstance(u, dict) or u.get("relation") not in P.RELATIONS or u.get("coverage") not in ("full", "part")
                or not isinstance(u.get("id"), str)):
            continue
        i = locate(u["id"], u.get("quote"), window)
        if i is not None:
            found.setdefault(original[i], {"id": original[i], "quote": u["quote"], "relation": u["relation"],
                                           "coverage": u["coverage"]})
    return found


# ------------------------------------------------------------------------------------------ the three steps
def annotate(x, units, model):
    """generator: yields a list of requests, receives their replies, returns the annotation"""
    context = [{"id": x["query_type"], "text": x["query"]}] if x["query"] else []
    target = {"target": x["summary"], "interpretation_context": context}
    rules = " ".join(filter(None, [P.FIND_TASK_RULES[x["task"]]] + [P.FIND_SOURCE_RULES[k] for k in x["source_forms"]]))
    (reply,) = yield [request("split", P.compose_prompt(P.SPLIT, P.SPLIT_RULES[x["task"]], P.SPLIT_EXAMPLES), target, model)]
    facts = parse_split(reply)
    if not facts:
        return {"id": x["id"], "status": "unknown" if facts is None else "no_facts", "facts": [], "source_set": []}

    parts = []  # per window: sentences under short ids, short id -> sentence id
    for w in windows(units):
        short = [{**u, "id": f"c{i}"} for i, u in enumerate(w, 1)]
        parts.append(({u["id"]: u for u in short}, {s["id"]: u["id"] for s, u in zip(short, w)}))
    listed = [{"fact": i, "text": f} for i, f in enumerate(facts, 1)]
    found = {f["fact"]: {} for f in listed}

    def collect(replies, step):
        entries = [parse_facts(reply, len(facts)) for reply in replies]
        for (window, original), by_fact in zip(parts, entries):
            for fact, e in (by_fact or {}).items():
                for i, record in parse_units(e, window, original).items():
                    found[fact].setdefault(i, {**record, "found_by": step})
        return None not in entries

    def source(window):
        return [{**display(u), "order": u["order"]} for u in window.values()]

    find = P.compose_prompt(P.FIND, rules, P.FIND_EXAMPLES)
    ok = collect((yield [request(f"find/{i}", find, {**target, "facts": listed, "source": source(w)}, model)
                         for i, (w, _) in enumerate(parts)]), "find")
    if ok:
        omission = P.compose_prompt(P.OMISSION, rules, P.OMISSION_RETURN)
        requests = []
        for i, (window, original) in enumerate(parts):
            back = {v: k for k, v in original.items()}
            requests.append(request(f"omission/{i}", omission, {**target, "source": source(window), "facts": [
                {**f, "already_listed": [back[u] for u in found[f["fact"]] if u in back]} for f in listed]}, model))
        ok = collect((yield requests), "omission")

    position = {u["id"]: k for k, u in enumerate(units)}
    located = sum(bool(v) for v in found.values())
    return {"id": x["id"],
            "status": "unknown" if not ok else "traced" if located == len(facts) else "partly_traced" if located else "untraced",
            "facts": [{"text": f["text"], "units": sorted(found[f["fact"]].values(), key=lambda r: position[r["id"]])}
                      for f in listed],
            "source_set": sorted({i for v in found.values() for i in v}, key=position.get)}


# ------------------------------------------------------------------------------------------ batches
def request_key(sample_id, stage, params):
    return hashlib.sha256(encode([sample_id, stage, params]).encode()).hexdigest()


class Batches:
    """replies by request hash; new requests go out as message batches"""

    def __init__(self, cache, max_usd, price):
        self.price = price
        self.path, self.log, self.max_usd, self.usd = Path(cache), Path(f"{cache}.batches"), max_usd, 0.0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.replies = {r["key"]: r["reply"] for r in read_jsonl(self.path)} if self.path.exists() else {}
        self.client = None

    def connect(self):
        if self.client is None:
            import anthropic
            self.client = anthropic.Anthropic(max_retries=8)
            if self.log.exists():  # batches of an interrupted run
                self.collect(set(self.log.read_text().split()))

    def collect(self, open_batches):
        while open_batches:
            for b in sorted(open_batches):
                if self.client.messages.batches.retrieve(b).processing_status != "ended":
                    continue
                with open(self.path, "a", encoding="utf-8") as f:
                    for r in self.client.messages.batches.results(b):
                        if r.result.type != "succeeded" or r.custom_id in self.replies:
                            continue
                        m = r.result.message
                        self.usd += sum(p * n for p, n in zip(self.price, (m.usage.input_tokens, m.usage.output_tokens))) / 1e6
                        self.replies[r.custom_id] = "".join(c.text for c in m.content if c.type == "text")
                        f.write(json.dumps({"key": r.custom_id, "reply": self.replies[r.custom_id]}, ensure_ascii=False) + "\n")
                open_batches.discard(b)
                self.log.write_text("\n".join(sorted(open_batches)))
                print(f"batch {b} done, {len(open_batches)} open, ${self.usd:.2f}", flush=True)
            if open_batches:
                time.sleep(POLL_SECONDS)

    def send(self, requests):
        """requests: {key: params}"""
        for attempt in range(3):
            todo = [k for k in requests if k not in self.replies]
            if not todo:
                return
            self.connect()
            todo = [k for k in todo if k not in self.replies]
            shards, shard, used = [], [], 0
            for k in todo:
                n = len(encode(requests[k]).encode()) + 110
                if shard and (len(shard) == SHARD_REQUESTS or used + n > SHARD_BYTES):
                    shards.append(shard)
                    shard, used = [], 0
                shard.append({"custom_id": k, "params": requests[k]})
                used += n
            shards += [shard] if shard else []
            for i in range(0, len(shards), MAX_INFLIGHT):
                if self.usd >= self.max_usd:
                    sys.exit(f"spending limit of ${self.max_usd} reached; run the same command again to continue")
                open_batches = set()
                for s in shards[i:i + MAX_INFLIGHT]:
                    open_batches.add(self.client.messages.batches.create(requests=s).id)
                    self.log.write_text("\n".join(sorted(open_batches)))
                self.collect(open_batches)
        missing = [k for k in requests if k not in self.replies]
        if missing:
            raise RuntimeError(f"{len(missing)} requests failed three times")


def run(targets, units, batches, model):
    """annotations of the targets, in order; all of them move through the three steps together"""
    steps = {x["id"]: annotate(x, units[x["source_id"]], model) for x in targets}
    waiting, done = {i: next(g) for i, g in steps.items()}, {}
    while waiting:
        keys = {i: [request_key(i, stage, params) for stage, params in rs] for i, rs in waiting.items()}
        batches.send({k: params for i, rs in waiting.items() for k, (_, params) in zip(keys[i], rs)})
        following = {}
        for i in waiting:
            try:
                following[i] = steps[i].send([batches.replies[k] for k in keys[i]])
            except StopIteration as end:
                done[i] = end.value
        waiting = following
    return [done[x["id"]] for x in targets]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/benchmark/natural.jsonl")
    ap.add_argument("--units", default="data/benchmark/units.jsonl")
    ap.add_argument("--cache", default="results/annotation/replies.jsonl")
    ap.add_argument("--model", choices=MODELS, default="claude-haiku-5-5")
    ap.add_argument("--limit", type=int, help="first N targets only")
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--out", default="data/benchmark/annotation.jsonl")
    args = ap.parse_args()
    targets, units = list(read_jsonl(args.data))[:args.limit], load_units(args.units)
    batches = Batches(args.cache, args.max_usd, MODELS[args.model][0])
    with open(args.out, "x", encoding="utf-8") as f:
        for i in range(0, len(targets), CHUNK):
            for a in run(targets[i:i + CHUNK], units, batches, args.model):
                f.write(json.dumps(a, ensure_ascii=False) + "\n")
            print(f"{min(i + CHUNK, len(targets))}/{len(targets)} targets", flush=True)


if __name__ == "__main__":
    main()
