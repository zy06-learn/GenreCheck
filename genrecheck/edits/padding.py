"""Padding edit: text of other sources of the same genre is added until the source has 1K, 2K, 4K or 8K tokens.

  python -m genrecheck.edits.padding --moving data/benchmark/moving.jsonl --out data/benchmark/padding.jsonl --max-usd 500

Base items: short sources (up to 900 tokens; up to 3,600 for papers and reports, which have few short sources), in each
genre as many as the moving edit keeps, its own base items first, and half of them unsupported where the genre has
enough. A level applies when the source has at most 90% of its tokens.

Filler: whole documents of other targets of the genre, those of the same dataset first, in a seeded random order. A
document is not used when it shares the source cluster, or names an entity or a number of the target or an entity of its
source sentences. The last document is cut at a sentence end, and the filler of a shorter level begins the filler of a
longer one. Claude Sonnet 5.5 reads the filler of the longest level in windows of 1,000 characters (NoLiMa, Modarressi
et al., 2025); a document with a window that supports or contradicts the target is replaced by the next one.

Conditions: orig-start (no filler), 1024-start to 8192-start (original source first), and for a third of the items
4096-middle and 4096-end.
"""
import argparse
import random
import re
from collections import Counter, defaultdict

import spacy

from genrecheck.claude import CachedClaude
from genrecheck.common import join_sources, load_units, read_jsonl
from genrecheck.edits.items import SEED, tokens, write_items

LEVELS = [1024, 2048, 4096, 8192]
MAX_SOURCE = {"papers": 3600, "reports": 3600}
DEFAULT_MAX_SOURCE = 900
FILL_LIMIT = 0.9  # largest share of a level that the original source may have
ENTITIES = {"PERSON", "ORG", "GPE", "LOC", "NORP", "FAC", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW"}
WINDOW, STRIDE = 1000, 800  # characters

SCAN = """You'll be given a text snippet and a claim afterward. You must decide, based only on the information in the text snippet, whether the snippet supports or contradicts the claim. The decision should either be based on a *direct mention* or a *strong inference*. IMPORTANT: The response should include an explanation leading to the final answer, ending with "Answer: supports" or "Answer: contradicts", or, if the snippet neither supports nor contradicts the claim, write N/A.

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


def choose_bases(items, checkable, counts, preferred):
    """in each genre, `counts` short items: preferred ones first, unsupported ones up to half"""
    rng, cells, out = random.Random(SEED), defaultdict(list), []
    for x in items:
        if x["id"] in checkable and x["ref_tokens"]["sources"] <= MAX_SOURCE.get(x["genre"], DEFAULT_MAX_SOURCE):
            cells[x["genre"], bool(x["faithful"])].append(x)
    for genre in sorted({g for g, _ in cells}):
        wrong, right = cells[genre, False], cells[genre, True]
        for cell in (wrong, right):
            rng.shuffle(cell)
            cell.sort(key=lambda x: x["id"] not in preferred)
        n = min(counts[genre], len(wrong) + len(right))
        n_right = min(len(right), n - min(len(wrong), n // 2))
        out += wrong[:n - n_right] + right[:n_right]
    return out


def choose_positions(bases):
    """a third of the items of each genre that reach 4,096 tokens"""
    out = set()
    for genre in sorted({x["genre"] for x in bases}):
        ids = [x["id"] for x in bases if x["genre"] == genre and x["ref_tokens"]["sources"] <= FILL_LIMIT * 4096]
        out |= set(random.Random(f"{SEED}/pos/{genre}").sample(ids, round(len(ids) / 3)))
    return out


def blocked(x, source_text, nlp):
    """patterns that a filler document must not contain"""
    entities = {e.text.strip() for e in nlp(x["summary"] + "\n" + source_text).ents if e.label_ in ENTITIES
                and len(e.text.strip()) >= 2 and re.search(r"[A-Z0-9]", e.text)}
    numbers = set(re.findall(r"\d+(?:[.,]\d+)?", x["summary"]))
    return ([re.compile(r"(?<!\w)" + re.escape(s) + r"(?!\w)", re.I) for s in entities] +
            [re.compile(r"(?<![\d.,])" + re.escape(n) + r"(?![\d])") for n in numbers])


def choose_filler(x, pool, patterns, need, excluded):
    """documents of the genre in seeded order, same dataset first, until they have `need` tokens"""
    docs = [d for d in pool if d["cluster"] != x["source_cluster_id"] and d["source_id"] != x["source_id"]
            and (x["id"], d["source_id"], d["doc"]) not in excluded]
    random.Random(f"{SEED}/{x['id']}").shuffle(docs)
    docs.sort(key=lambda d: d["dataset"] != x["dataset"])
    out, total = [], 0
    for d in docs:
        if not any(p.search(d["text"]) for p in patterns):
            out.append(d)
            total += tokens(d["text"]) + 2
            if total >= need:
                break
    return out


def fit(x, docs, level, units):
    """the beginning of the filler that brings the source closest to `level` tokens"""
    size = lambda filler: tokens(join_sources(x["sources"] + filler))
    out = []
    for d in docs:
        if size(out + [d["text"]]) <= level:
            out.append(d["text"])
            continue
        best = None
        for end in sorted(u["end"] for u in units[d["source_id"]] if u["doc"] == d["doc"]) or [len(d["text"])]:
            part = d["text"][:end].rstrip()
            n = size(out + [part])
            if best is None or abs(n - level) < abs(best[0] - level):
                best = n, part
            if n > level:
                break
        if abs(best[0] - level) <= abs(size(out) - level):
            out.append(best[1])
        break
    return out


def place(source, filler, position):
    if position == "start":
        return source + filler
    if position == "end":
        return filler + source
    lens = [tokens(f) for f in filler]
    half = min(range(len(filler) + 1), key=lambda k: abs(sum(lens[:k]) - sum(lens) / 2))
    return filler[:half] + source + filler[half:]


def windows(text):
    return [text[i:i + WINDOW] for i in range(0, max(len(text) - (WINDOW - STRIDE), 1), STRIDE)]


def scan(claude, longest):
    """(base id, source id, document) of the filler documents that bear on the target; longest: [(item, docs, filler)]"""
    keys, prompts = [], []
    for x, docs, filler in longest:
        for d, text in zip(docs, filler):
            for w in windows(text):
                keys.append((x["id"], d["source_id"], d["doc"]))
                prompts.append((None, [SCAN.format(chunk=w, claim=x["summary"])]))
    replies = claude.ask(prompts, 400)
    return {k for k, r in zip(keys, replies)
            if re.search(r"Answer:\s*(supports|contradicts)", r, re.I) or not re.search(r"N/?A", r)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/benchmark/natural.jsonl")
    ap.add_argument("--units", default="data/benchmark/units.jsonl")
    ap.add_argument("--annotation", default="data/benchmark/annotation.jsonl")
    ap.add_argument("--moving", default="data/benchmark/moving.jsonl")
    ap.add_argument("--cache", default="results/edits/padding_cache.jsonl")
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--out", default="data/benchmark/padding.jsonl")
    args = ap.parse_args()
    items, units = list(read_jsonl(args.data)), load_units(args.units)
    annotation = {a["id"]: a for a in read_jsonl(args.annotation)}
    moved = {r["edit"]["base_id"]: r["genre"] for r in read_jsonl(args.moving)}
    checkable = {i for i, a in annotation.items() if a["status"] != "no_facts"}
    bases = choose_bases(items, checkable, Counter(moved.values()), moved)

    pool = defaultdict(dict)
    for x in items:
        for k, text in enumerate(x["sources"]):
            pool[x["genre"]].setdefault((x["source_id"], k), {
                "source_id": x["source_id"], "doc": k, "cluster": x["source_cluster_id"], "dataset": x["dataset"], "text": text})
    nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    patterns = {}
    for x in bases:
        by_id = {u["id"]: u["text"] for u in units[x["source_id"]]}
        patterns[x["id"]] = blocked(x, " ".join(by_id[i] for i in annotation[x["id"]]["source_set"]), nlp)

    def levels(x):
        return [level for level in LEVELS if x["ref_tokens"]["sources"] <= FILL_LIMIT * level]

    def filler(x, excluded=frozenset()):
        need = LEVELS[-1] - x["ref_tokens"]["sources"] + 64
        return choose_filler(x, pool[x["genre"]].values(), patterns[x["id"]], need, excluded)

    first = {x["id"]: filler(x) for x in bases}
    flagged = scan(CachedClaude(args.cache, args.max_usd),
                   [(x, first[x["id"]], fit(x, first[x["id"]], LEVELS[-1], units)) for x in bases])
    print(len(bases), "base items;", len(flagged), "filler documents replaced")
    replaced, positions = {i for i, _, _ in flagged}, choose_positions(bases)

    def edited():
        for x in bases:
            docs = filler(x, flagged) if x["id"] in replaced else first[x["id"]]
            yield x, "orig-start", x["sources"]
            for level in levels(x):
                text = fit(x, docs, level, units)
                for position in ["start"] + (["middle", "end"] if level == 4096 and x["id"] in positions else []):
                    yield x, f"{level}-{position}", place(x["sources"], text, position)

    write_items(args.out, edited())


if __name__ == "__main__":
    main()
