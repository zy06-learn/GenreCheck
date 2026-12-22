"""Moving edit: the source sentences of a target are moved together or apart; nothing is added or removed.

  python -m genrecheck.edits.moving --out data/benchmark/moving.jsonl --max-usd 250

Base items: every target whose information lies in two or more places of the source. Conditions
  original          the natural source
  decontextualized  the sentences that will move are rewritten to stand alone, and stay where they are
  gathered          the rewritten sentences next to each other, around the centre of their original positions
  spread            the rewritten sentences evenly over 80% of the source
  control           as many other sentences of similar length, rewritten in the same way, moved to the positions of spread
Transcripts move whole turns with their speaker label. Places in different documents move whole documents, without
rewriting.

Rewriting follows QaDecontext (Newman et al., 2023) with Claude Sonnet 5.5: questions about what is unclear in the
passage, answers from the text before it, and the answers added in square brackets. A rewrite is accepted when every
question has an answer without hedging and the passage without its brackets keeps the original words. A base item is
kept when all its source passages are accepted, and has the control when its control passages are accepted as well.
"""
import argparse
import itertools
import random
import re
from collections import Counter

from genrecheck.claude import CachedClaude
from genrecheck.common import load_units, read_jsonl
from genrecheck.dimensions.context import passages
from genrecheck.dimensions.distribution import blocks, places
from genrecheck.edits.items import SEED, tokens, write_items

SPREAD = 0.8  # share of the source that the places cover after spreading
CONTEXT_CHARS = 6000  # text before a passage that the answers may come from

QUESTIONS = """The following text is from a document, but might include language that requires more context to understand. The language might be vague (like "their results" or "he") or might refer to something said earlier (like "that" or "the proposal"). Write questions that ask for clarifications. If the language is clear, write "No questions.".

Guidelines:
* Write the one, two, or three most important questions. Do not write unimportant questions.
* Do not ask questions whose answer is in the snippet.
* A speaker label at the start (like "Anna:") tells who is speaking; do not ask who the speaker is.

Example:
Snippet: "In spirit, their system comes closest to our model; however, they do not address the problem of type compatibility."
Questions:
- Whose system is "their system"?
- What is "our model"?

Example:
Snippet: "The museum on Elm Street opened in 1998 and is free on Sundays."
Questions:
No questions.

Snippet: "{snippet}"
Questions:"""

ANSWER = """Using the given information from the document, answer the question about "text snippet" below.

Text that comes before the snippet in the document: "{context}"

Text snippet: "{snippet}"

Given the above information, please answer the following question. Keep your answer concise and informative. It should be at most a sentence long. If you cannot find the answer, then write "No answer.":
Question: {question}"""

REWRITE = """The following "text snippet" will be quoted in an article using the Chicago Manual of Style. The following questions were answered using information from the document. Rewrite the "text snippet" into quote format by adding the answers in-between square brackets.

Information from the document:
{qa}

Text snippet: "{snippet}"

Instructions:
Using the given information, please rewrite the text snippet by adding additional information into square brackets.
For example: the snippet "He agreed" becomes "He [John Park] agreed".
For example: the snippet "Anna: I second that." becomes "Anna: I second that [the motion to extend the bus lane]."
* Do not change, remove or reorder any other words of the snippet, and keep a speaker label at the start exactly as it is.
* Do not add any information that is not in the answers.
Rewritten snippet:"""

HEDGE = re.compile(r"\b(likely|probably|possibly|presumably|perhaps|maybe|unclear|it seems|seems to|might|may be|"
                   r"could be|not (?:explicitly )?(?:specified|stated|mentioned|said|clear)|"
                   r"(?:does|do|did)n'?t (?:specify|say|state|mention)|(?:does|do|did) not (?:specify|say|state|mention))\b", re.I)


# ------------------------------------------------------------------------------------------ layout of a source
def runs_of(indices):
    """consecutive indices as lists"""
    out = []
    for i in sorted(indices):
        if out and out[-1][-1] == i - 1:
            out[-1].append(i)
        else:
            out.append([i])
    return out


class Layout:
    """the source as movable segments, the runs of segments that hold the information, and the control segments"""

    def __init__(self, x, units, annotation):
        by_id = {u["id"]: u for u in units}
        ids = set(places(annotation["facts"], by_id))
        docs = sorted({by_id[i]["doc"] for i in ids})
        self.x, self.doc = x, docs[0] if len(docs) == 1 else None
        if self.doc is not None:
            self.segments = passages(x["sources"][self.doc], [u for u in units if u["doc"] == self.doc])
        else:
            self.segments = [(t, [u["id"] for u in units if u["doc"] == k]) for k, t in enumerate(x["sources"])]
        self.texts = [t for t, _ in self.segments]
        self.source = {k for k, (_, us) in enumerate(self.segments) if ids & set(us)}
        self.runs = runs_of(self.source)
        self.control = self.choose_control() if len(self.runs) >= 2 else []

    def choose_control(self):
        """one segment away from the source segments per run, of the closest length"""
        lens = [tokens(t) for t in self.texts]
        free = [k for k in range(len(lens)) if not {k - 1, k, k + 1} & self.source]
        rng, out = random.Random(f"{SEED}/{self.x['id']}"), []
        for size in [sum(lens[i] for i in run) for run in self.runs]:
            candidates = sorted((abs(lens[k] - size), rng.random(), k) for k in free if k not in out)
            if candidates:
                out.append(candidates[0][2])
        return out if len(out) == len(self.runs) else []


def join(seq):
    """one text again; a segment without a separator at its end gets the usual one of the document"""
    sep = "\n" if sum(t.endswith("\n") for t in seq) >= len(seq) / 2 else " "
    out = []
    for k, t in enumerate(seq):
        if k < len(seq) - 1 and not t[-1:].isspace():
            t = t + sep
        if k == len(seq) - 1:
            t = t.rstrip()
        out.append(t)
    return "".join(out)


def positions(centre, sizes, total, spread):
    """start offsets of the runs: one block around the centre, or evenly over SPREAD of the source"""
    if not spread:
        start = min(max(0, centre - sum(sizes) / 2), total - sum(sizes))
        return [start + sum(sizes[:k]) for k in range(len(sizes))]
    width = SPREAD * total
    mids = [centre - width / 2 + j * width / (len(sizes) - 1) for j in range(len(sizes))]
    shift = max(0 - (mids[0] - sizes[0] / 2), 0) - max((mids[-1] + sizes[-1] / 2) - total, 0)
    return [m + shift - z / 2 for m, z in zip(mids, sizes)]


def rearrange(lens, runs, starts):
    """order of the segments after the runs are taken out and put back near the given token offsets"""
    moving = {i for run in runs for i in run}
    order = [i for i in range(len(lens)) if i not in moving]
    for run, start in sorted(zip(runs, starts), key=lambda z: z[1]):
        before, at = 0, len(order)
        for k, i in enumerate(order):
            if before >= start:
                at = k
                break
            before += lens[i]
        order[at:at] = run
    return order


# ------------------------------------------------------------------------------------------ rewriting
def parse_questions(reply):
    if re.search(r"no questions", reply, re.I):
        return []
    lines = [re.sub(r"^\s*[-*\d.)]+\s*", "", l).strip() for l in reply.strip().splitlines()
             if l.strip().startswith(("-", "*")) or re.match(r"\s*\d+[.)]", l)]
    return [q for q in lines if q.endswith("?")][:3] or None


def letters(text):
    """the text without spaces, with one form of quotes and dashes"""
    return re.sub(r"\s+", "", text.translate(str.maketrans("‘’“”–—", "''\"\"--")).replace("''", '"'))


def decontextualize(claude, jobs):
    """jobs: {key: (passage, text before it)}; returns the accepted passages and the outcome of every job"""
    def ask(prompts, max_tokens):
        return dict(zip(prompts, claude.ask([(None, [p]) for p in prompts.values()], max_tokens)))

    final, outcome = {}, {}
    questions = {k: parse_questions(r) for k, r in
                 ask({k: QUESTIONS.format(snippet=t) for k, (t, _) in jobs.items()}, 300).items()}
    replies = ask({(k, n): ANSWER.format(context=jobs[k][1] or "(none)", snippet=jobs[k][0], question=q)
                   for k, qs in questions.items() for n, q in enumerate(qs or [])}, 200)
    prompts = {}
    for k, qs in questions.items():
        if qs is None:
            outcome[k] = "unusable reply"
        elif not qs:
            outcome[k], final[k] = "clear as it is", jobs[k][0]
        else:
            answers = [replies[k, n].strip() for n in range(len(qs))]
            if any(not a or re.search(r"no answer", a, re.I) for a in answers):
                outcome[k] = "no answer in the text"
            elif any(HEDGE.search(a) for a in answers):
                outcome[k] = "hedged answer"
            else:
                facts = "\n".join(f"Question: {q}\nAnswer: {a}" for q, a in zip(qs, answers))
                prompts[k] = REWRITE.format(qa=facts, snippet=jobs[k][0])
    for k, reply in ask(prompts, 600).items():
        text = reply.strip().strip('"').strip()
        if text and letters(re.sub(r"\s*\[[^\]]*\]", "", text)) == letters(jobs[k][0]):
            outcome[k], final[k] = "rewritten", text
        else:
            outcome[k] = "original words changed"
    return final, outcome


# ------------------------------------------------------------------------------------------ edited items
def edit(layout, accepted):
    """{condition: sources} of one base item, or {} when a source passage was not accepted"""
    x, texts, control = layout.x, list(layout.texts), layout.control
    if layout.doc is not None:
        key = lambda k: (x["id"], k)
        if not all(key(k) in accepted for k in layout.source):
            return {}
        if not all(key(k) in accepted for k in control):
            control = []
        for k in [*layout.source, *control]:
            texts[k] = accepted[key(k)] + texts[k][len(texts[k].rstrip()):]  # keep the space after the passage
    lens = [tokens(t) for t in texts]
    ends = list(itertools.accumulate([0] + lens))
    centre = sum((ends[r[0]] + ends[r[-1] + 1]) / 2 for r in layout.runs) / len(layout.runs)
    sizes = [sum(lens[i] for i in r) for r in layout.runs]
    orders = {"decontextualized": list(range(len(texts))),
              "gathered": rearrange(lens, layout.runs, positions(centre, sizes, ends[-1], spread=False)),
              "spread": rearrange(lens, layout.runs, positions(centre, sizes, ends[-1], spread=True))}
    if control:
        orders["control"] = rearrange(lens, [[k] for k in control],
                                      positions(centre, [lens[k] for k in control], ends[-1], spread=True))
    out = {"original": list(x["sources"])}
    for condition, order in orders.items():
        moved = [texts[i] for i in order]
        if layout.doc is None:
            out[condition] = moved
        else:
            out[condition] = list(x["sources"])
            out[condition][layout.doc] = join(moved)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/benchmark/natural.jsonl")
    ap.add_argument("--units", default="data/benchmark/units.jsonl")
    ap.add_argument("--annotation", default="data/benchmark/annotation.jsonl")
    ap.add_argument("--cache", default="results/edits/moving_cache.jsonl")
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--out", default="data/benchmark/moving.jsonl")
    args = ap.parse_args()
    units, annotation = load_units(args.units), {a["id"]: a for a in read_jsonl(args.annotation)}
    layouts = []
    for x in read_jsonl(args.data):
        a = annotation[x["id"]]
        if a["source_set"]:
            by_id = {u["id"]: u for u in units[x["source_id"]]}
            if blocks(places(a["facts"], by_id), by_id) >= 2:
                layout = Layout(x, units[x["source_id"]], a)
                if len(layout.runs) >= 2:
                    layouts.append(layout)
    jobs = {(l.x["id"], k): (l.texts[k].strip(), "".join(l.texts[:k])[-CONTEXT_CHARS:].strip())
            for l in layouts if l.doc is not None for k in sorted(l.source) + l.control}
    accepted, outcome = decontextualize(CachedClaude(args.cache, args.max_usd), jobs)
    print(len(layouts), "base items;", dict(Counter(outcome.values())))
    write_items(args.out, ((l.x, condition, sources) for l in layouts for condition, sources in edit(l, accepted).items()))


if __name__ == "__main__":
    main()
