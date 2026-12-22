"""Numerical reasoning: no numbers in the target, numbers copied from the source sentences, or derived numbers.

  python -m genrecheck.dimensions.numbers --out results/dimensions/numbers.csv

Quantity phrases come from the segmenter of QuanTemp (Venktesh et al., 2024), which needs a Stanford CoreNLP server on
localhost:9000. A target is "copied" when the numbers of every phrase appear among the source sentences (number words
and scales such as "2.5 million" are normalized), and "derived" when at least one phrase has a number that does not.
"""
import argparse
import csv
import re
from concurrent.futures import ThreadPoolExecutor

from genrecheck.common import load_units, read_jsonl
from genrecheck.dimensions.quantity_segmenter import Segmenter

CITE = re.compile(r"\s*\[\d+(?:\s*[,;–-]\s*\d+)*\]")
POINTER = re.compile(r"\b(?:passages?|documents?|articles?|sources?|docs?)\s*#?\s*\d+(?:\s*(?:,|and|&)\s*\d+)*", re.I)
PREAMBLE = re.compile(r"(?im)^[^\n]*\b(?:here(?:'s| is)|below is)\b[^\n]*:[ \t]*$|^[^\n]*\b(?:with)?in\s+\d+\s+words\b[^\n]*:[ \t]*$")
SPEAKER = re.compile(r"#*\b(?:person|speaker)\s?\d+\b#*", re.I)
UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if i >= 2}
SCALE = {"hundred": 100, "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
SCALE_ABBR = {"k": 1e3, "m": 1e6, "mn": 1e6, "bn": 1e9, "b": 1e9}
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?|\.\d+")
WORDS = re.compile(r"[a-z]+(?:-[a-z]+)?", re.I)


def clean(text):
    """drop generator preambles, speaker placeholders, citation markers and source pointers"""
    return SPEAKER.sub("Speaker", POINTER.sub(" ", CITE.sub("", PREAMBLE.sub(" ", text)))).strip()


def norm(x):
    return round(float(x), 6)


def values(text, pool=False):
    """numbers in a text; with pool, also the parts of a decimal, as in \"3.12\" for a date"""
    out = set()
    low = text.lower()
    for m in NUM.finditer(low):
        s = m.group().replace(",", "")
        if s.count(".") > 1 or s in ("", "."):
            continue
        v = float(s)
        out.add(norm(v))
        if pool and "." in s:
            out.update(norm(p) for p in s.split(".") if p)
        nxt = low[m.end():m.end() + 12].lstrip(" -")
        w = re.match(r"[a-z]+", nxt)
        if w and (w.group() in SCALE or w.group() in SCALE_ABBR):
            out.add(norm(v * SCALE.get(w.group(), SCALE_ABBR.get(w.group(), 1))))
    total, cur, have = 0, 0, False
    for t in WORDS.findall(low) + ["<end>"]:
        parts = t.split("-")
        if all(p in UNITS or p in TENS for p in parts) and t != "<end>":
            cur += sum(UNITS.get(p, 0) + TENS.get(p, 0) for p in parts); have = True
        elif t == "hundred" and have:
            cur *= 100
        elif t in SCALE and have:
            total, cur = total + cur * SCALE[t], 0
        else:
            if have:
                out.add(norm(total + cur))
            total, cur, have = 0, 0, False
    return out


def leaves(traversal):
    """[(tag, word)] of a QuanTemp prefix traversal "( NP ( CD 29 ) ( NNS seasons ) )" """
    out = []
    for i in range(len(traversal) - 3):
        if traversal[i] == "(" and traversal[i + 3] == ")" and traversal[i + 1] not in "()" and traversal[i + 2] not in "()":
            out.append((traversal[i + 1], traversal[i + 2]))
    return out


def quantities(segmenter, text):
    """number strings of each distinct quantity phrase, without numbers in names such as COVID-19; None if the parse fails"""
    try:
        trav = segmenter.segment(text)
    except Exception:
        return None
    res, seen = [], set()
    for t in trav:
        lv = leaves(t)
        nums = []
        for k, (tag, w) in enumerate(lv):
            if tag != "CD":
                continue
            if k >= 2 and lv[k - 1][0] == "HYPH" and re.search(r"[A-Za-z]$", lv[k - 2][1]):  # "COVID - 19"
                continue
            nums.append(w)
        if not nums:
            continue
        s = " ".join(w for _, w in lv)
        if s in seen:
            continue
        seen.add(s)
        res.append(" ".join(nums))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/benchmark/natural.jsonl")
    ap.add_argument("--units", default="data/benchmark/units.jsonl")
    ap.add_argument("--annotation", default="data/benchmark/annotation.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    targets = list(read_jsonl(args.data))
    segmenter = Segmenter()
    with ThreadPoolExecutor(16) as pool:
        phrases = list(pool.map(lambda x: quantities(segmenter, clean(x["summary"])), targets))
    print(f"{sum(p is None for p in phrases)} of {len(targets)} targets could not be parsed")
    units, annotation = load_units(args.units), {a["id"]: a for a in read_jsonl(args.annotation)}
    with open(args.out, "x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "numbers"])
        for x, found in zip(targets, phrases):
            chosen = set(annotation[x["id"]]["source_set"])
            if found is None or not chosen:
                continue
            pool = values(" ".join(u["text"] for u in units[x["source_id"]] if u["id"] in chosen), pool=True)
            w.writerow([x["id"], "none" if not found else "copied" if all(values(p) <= pool for p in found) else "derived"])


if __name__ == "__main__":
    main()
