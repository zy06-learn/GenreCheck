"""Information density, information dispersion and abstractiveness, from the source annotation and the texts.

  python -m genrecheck.dimensions.distribution --out results/dimensions/distribution.csv

Per target
  density         tokens of the source sentences / tokens of the source
  dispersion      tokens between the end of the first place and the start of the last place, in reading order, / tokens
                  of the source; 0 when the information lies in one place. A fact with a source sentence that states it
                  in full uses one such sentence; a fact with partial sentences uses all of them; among the combinations,
                  the one with the fewest places, then the fewest tokens, counts. Adjacent sentences are one place.
  overlap         share of target words inside word sequences shared with the source sentences (greedy longest match,
                  Grusky et al., 2018); abstractiveness = 1 - overlap
  overlap_source  the same against the whole source
Targets without a located fact have no density, dispersion or overlap.
"""
import argparse
import csv
import itertools
import re
from pathlib import Path

from genrecheck.common import load_units, read_jsonl

MAX_COMBINATIONS = 4096
WORD = re.compile(r"\w+", re.UNICODE)
COLUMNS = ["id", "density", "places", "dispersion", "overlap", "overlap_source"]


def words(text):
    return [w.lower() for w in WORD.findall(text)]


def coverage(target, text):
    """Grusky et al. (2018) greedy extractive fragments: share of target words covered."""
    a, s = words(target), words(text)
    if not a:
        return None
    pos = {}
    for j, w in enumerate(s):
        pos.setdefault(w, []).append(j)
    i, covered = 0, 0
    while i < len(a):
        best = 0
        for j in pos.get(a[i], ()):
            k = 0
            while i + k < len(a) and j + k < len(s) and a[i + k] == s[j + k]:
                k += 1
            best = max(best, k)
        if best:
            covered += best
            i += best
        else:
            i += 1
    return covered / len(a)


def blocks(ids, by_id):
    o = sorted((by_id[i]["doc"], by_id[i]["order"]) for i in ids)
    return sum(k == 0 or d != o[k - 1][0] or r != o[k - 1][1] + 1 for k, (d, r) in enumerate(o))


def places(facts, by_id):
    """ids of the source sentences that count, one place per fact"""
    opts = []
    for f in facts:
        if f["units"]:
            full = sorted({u["id"] for u in f["units"] if u["coverage"] == "full"})
            opts.append([[i] for i in full] if full else [sorted({u["id"] for u in f["units"]})])
    if len(list(itertools.islice(itertools.product(*opts), MAX_COMBINATIONS + 1))) > MAX_COMBINATIONS:
        opts = [o[:1] for o in opts]
    best = None
    for comb in itertools.product(*opts):
        ids = sorted({i for g in comb for i in g})
        key = (blocks(ids, by_id), sum(by_id[i]["tokens"] for i in ids), ids)
        best = key if best is None or key < best else best
    return best[2]


def span_tokens(ids, units):
    """tokens strictly between the end of the first block and the start of the last block, in reading order"""
    seq = sorted(units, key=lambda u: (u["doc"], u["order"]))
    idx = {u["id"]: k for k, u in enumerate(seq)}
    ks = sorted(idx[i] for i in ids)
    first_end = ks[0]
    while first_end + 1 < len(seq) and first_end + 1 in ks and seq[first_end + 1]["doc"] == seq[first_end]["doc"]:
        first_end += 1
    last_start = ks[-1]
    while last_start - 1 >= 0 and last_start - 1 in ks and seq[last_start - 1]["doc"] == seq[last_start]["doc"]:
        last_start -= 1
    if last_start <= first_end:
        return 0
    return sum(u["tokens"] for u in seq[first_end + 1:last_start])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/benchmark/natural.jsonl")
    ap.add_argument("--units", default="data/benchmark/units.jsonl")
    ap.add_argument("--annotation", default="data/benchmark/annotation.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    units_of, annotation = load_units(args.units), {a["id"]: a for a in read_jsonl(args.annotation)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for x in read_jsonl(args.data):
            row = {"id": x["id"], "overlap_source": coverage(x["summary"], "\n\n".join(x["sources"]))}
            a, units = annotation[x["id"]], units_of[x["source_id"]]
            chosen = a["source_set"]
            if chosen:
                by_id = {u["id"]: u for u in units}
                total = sum(u["tokens"] for u in units)
                row["density"] = sum(by_id[i]["tokens"] for i in chosen) / total
                row["overlap"] = coverage(x["summary"], " ".join(by_id[i]["text"] for i in chosen))
                ids = places(a["facts"], by_id)
                row["places"] = blocks(ids, by_id)
                row["dispersion"] = span_tokens(ids, units) / total
            w.writerow(row)


if __name__ == "__main__":
    main()
