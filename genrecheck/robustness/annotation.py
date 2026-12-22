"""Quality of the source annotation: a second run with a stronger model, and a third model that judges the disagreements.

  python -m genrecheck.robustness.sample --by genre --size 100 --out data/benchmark/annotation_sample.jsonl
  python -m genrecheck.annotation.trace --data data/benchmark/annotation_sample.jsonl --model claude-sonnet-5-5 \
      --cache results/annotation/replies_second.jsonl --out data/benchmark/annotation_second.jsonl --max-usd 60
  python -m genrecheck.robustness.annotation --second data/benchmark/annotation_second.jsonl --max-usd 40 \
      --out results/annotation_quality

The third reader (Claude Opus 5.5) sees, for each target that both runs located, the source sentences listed by only one
run (at most 40) and up to five listed by both, shuffled, with their neighbours as context and without the run that listed
them. It says for each whether it states any part of the target's information. The share of "yes" in each group, scaled
to the size of the group, gives the number of relevant sentences, and from it the precision and recall of each run.

Outputs: agreement.csv (status and source sentences of the two runs, per genre) and adjudication.csv (precision and
recall of each run against the third reader, per genre), with bootstrap intervals over targets
"""
import json
import random
import re

import numpy as np
import pandas as pd

from genrecheck.analysis.common import B, arguments, write
from genrecheck.claude import CachedClaude
from genrecheck.common import GENRES, load_units, read_jsonl

MODEL = "claude-opus-5-5"
PRICE = {"input_tokens": 4.0, "output_tokens": 20.0}  # USD per million tokens
MAX_ONE_RUN, MAX_BOTH, SEED = 40, 5, 20261213
PROMPT = """You will read a target sentence from a model-written text and numbered passages from its source. For each numbered passage, decide whether the passage itself states any part of the information in the target sentence, whether it supports or contradicts it. Context lines in brackets are only there to help you read the passage; judge the passage, not the context. A passage that only mentions the same person or topic without stating any of the target's information is "no".
{prefix}
Target sentence: {target}

{passages}

Answer with one JSON object mapping each passage number to "yes" or "no", e.g. {{"1": "yes", "2": "no"}}, and nothing else."""


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    chance = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b))
    return float(((a == b).mean() - chance) / (1 - chance)) if chance < 1 else np.nan


def mean_ci(name, values, rng):
    v = np.asarray(values, float)
    draws = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return {name: v.mean(), f"{name}_lo": np.percentile(draws, 2.5), f"{name}_hi": np.percentile(draws, 97.5)}


def question(x, units, first, second, rng):
    """prompt for one target and the sentences it asks about, or None"""
    position = {u["id"]: k for k, u in enumerate(units)}
    one, both = sorted(first ^ second), sorted(first & second)
    asked = (rng.sample(one, MAX_ONE_RUN) if len(one) > MAX_ONE_RUN else one)
    asked = sorted(asked) + sorted(rng.sample(both, min(MAX_BOTH, len(both))))
    rng.shuffle(asked)
    show = lambda u: (f"{u['speaker']}: " if u.get("speaker") else "") + u["text"]
    passages = []
    for n, i in enumerate(asked, 1):
        k = position[i]
        near = lambda j: 0 <= j < len(units) and units[j]["doc"] == units[k]["doc"]
        before = f"[before: {show(units[k - 1])}]\n" if near(k - 1) else ""
        after = f"\n[after: {show(units[k + 1])}]" if near(k + 1) else ""
        passages.append(f"Passage {n}:\n{before}>>> {show(units[k])}{after}")
    prefix = f"\nEarlier text of the same output (context only): {x['output_prefix']}\n" if x.get("output_prefix") else ""
    return PROMPT.format(prefix=prefix, target=x["summary"], passages="\n\n".join(passages)), asked


def parse(reply, n):
    try:
        answers = json.loads(re.search(r"\{.*\}", reply, re.S).group(0))
    except (AttributeError, json.JSONDecodeError):
        return [None] * n
    return [{"yes": True, "no": False}.get(str(answers.get(str(k), "")).strip().lower()) for k in range(1, n + 1)]


def main():
    args = arguments(__doc__, data=("data/benchmark/natural.jsonl", "targets"),
                     units=("data/benchmark/units.jsonl", "source sentences"),
                     first=("data/benchmark/annotation.jsonl", "annotation of the benchmark"),
                     second=("data/benchmark/annotation_second.jsonl", "annotation of a sample by a second model"),
                     cache=("results/annotation/adjudication.jsonl", "replies of the third reader"), max_usd=("40", "limit"))
    second = {a["id"]: a for a in read_jsonl(args.second)}
    first = {a["id"]: a for a in read_jsonl(args.first) if a["id"] in second}
    targets = {x["id"]: x for x in read_jsonl(args.data) if x["id"] in second}
    units, rng = load_units(args.units), np.random.default_rng(SEED)
    rows = []
    for i, x in targets.items():
        a, b = set(first[i]["source_set"]), set(second[i]["source_set"])
        rows.append({"id": i, "genre": x["genre"], "a": a, "b": b, "status_a": first[i]["status"], "status_b": second[i]["status"],
                     "located": bool(a and b), "precision": len(a & b) / len(a) if a else np.nan,
                     "recall": len(a & b) / len(b) if b else np.nan})
    d = pd.DataFrame(rows)
    out = []
    for g in ["all"] + GENRES:
        x = d if g == "all" else d[d.genre == g]
        y = x[x.located]
        if len(y):
            out.append({"setting": g, "n": len(x), "status_equal": 100 * (x.status_a == x.status_b).mean(),
                        "status_kappa": kappa(x.status_a, x.status_b), "located_by_both": len(y),
                        "sentences_first": y.a.map(len).mean(), "sentences_second": y.b.map(len).mean(),
                        **mean_ci("precision", 100 * y.precision, rng), **mean_ci("recall", 100 * y.recall, rng)})
    write(args.out, "agreement", out)

    draw, y = random.Random(SEED), d[d.located].sort_values("id").reset_index(drop=True)
    asked = [question(targets[r.id], units[targets[r.id]["source_id"]], r.a, r.b, draw) for r in y.itertuples()]
    claude = CachedClaude(args.cache, float(args.max_usd), MODEL, PRICE, thinking=None)
    replies = claude.ask([(None, [p]) for p, _ in asked], 3000)
    groups = lambda r: {"both": r.a & r.b, "first": r.a - r.b, "second": r.b - r.a}
    answers = [{k: [v for i, v in zip(ids, parse(reply, len(ids))) if i in members and v is not None]
                for k, members in groups(r).items()} for r, (_, ids), reply in zip(y.itertuples(), asked, replies)]
    pooled = {k: np.mean([v for a in answers for v in a[k]]) for k in ("both", "first", "second")}
    print("share accepted by the third reader:", {k: round(100 * v, 1) for k, v in pooled.items()})
    rows = []
    for r, a in zip(y.itertuples(), answers):
        n = {k: len(members) * (np.mean(a[k]) if a[k] else pooled[k]) for k, members in groups(r).items()}
        total = sum(n.values())
        if total:
            rows.append({"genre": r.genre, "precision_first": 100 * (n["both"] + n["first"]) / len(r.a),
                         "recall_first": 100 * (n["both"] + n["first"]) / total,
                         "precision_second": 100 * (n["both"] + n["second"]) / len(r.b),
                         "recall_second": 100 * (n["both"] + n["second"]) / total, "relevant": total})
    d, out = pd.DataFrame(rows), []
    for g in ["all"] + GENRES:
        x = d if g == "all" else d[d.genre == g]
        if len(x):
            row = {"setting": g, "n": len(x)}
            for k in d.columns[1:]:
                row.update(mean_ci(k, x[k], rng))
            out.append(row)
    write(args.out, "adjudication", out)


if __name__ == "__main__":
    main()
