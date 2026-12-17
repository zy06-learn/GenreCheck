"""RQ2 dimension I3 numerical reasoning (2026-12-09), CPU only, read-only on all inputs.

Per target of the 2026-11-16 core set:
  mentions  = spaCy (en_core_web_sm) entities of the seven quantity types used by Zhao et al. (Findings EMNLP 2020):
              CARDINAL, DATE, MONEY, ORDINAL, PERCENT, QUANTITY, TIME, plus any digit run outside those entities
              that is not part of a name or code ("COVID-19");
              a mention counts only if it carries a numeric value (digits or a spelled cardinal such as "three")
  cleaning  = before tagging, preamble lines of the generator ("Here's the summary within 46 words:"), speaker placeholders ("Speaker 4", "#Person1#"), citation markers ("[2]", "[1, 3]", "[4-6]") and source pointers ("passage 2",
              "document 3", "article 1", "source 2", "doc 1") are removed; spelled ordinals ("first") give no value
  values    = every number in a mention, normalised (commas dropped, "2.5 million" also gives 2500000, "40%" -> 40)
  matching  = a mention is copied if all its values occur among the numbers of the text it is matched against
  stratum   = none (no mention) / copied (every mention copied) / not_in_set (at least one mention not copied)
Matched against the source-set units of the tracing (main) and against the whole source (robustness).
Targets without a source set get no source-set stratum.

Usage (project root): envs/main/bin/python scripts/rq2_i3_numbers_v2_20261209.py OUT_DIR    (OUT_DIR must not exist)
"""
import csv, json, re, sqlite3, sys
from collections import Counter, defaultdict
from pathlib import Path

import spacy

DATA = Path("data/benchmark_v2/natural_20261116.jsonl")
TR = Path("results/source_tracing_v51_20261116_full")
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=False)
TYPES = {"CARDINAL", "DATE", "MONEY", "ORDINAL", "PERCENT", "QUANTITY", "TIME"}

CITE = re.compile(r"\s*\[\d+(?:\s*[,;–-]\s*\d+)*\]")
POINTER = re.compile(r"\b(?:passages?|documents?|articles?|sources?|docs?)\s*#?\s*\d+(?:\s*(?:,|and|&)\s*\d+)*", re.I)
UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if i >= 2}
SCALE = {"hundred": 100, "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
SCALE_ABBR = {"k": 1e3, "m": 1e6, "mn": 1e6, "bn": 1e9, "b": 1e9}
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?|\.\d+")
WORDS = re.compile(r"[a-z]+(?:-[a-z]+)?", re.I)


PREAMBLE = re.compile(r"(?im)^[^\n]*\b(?:here(?:'s| is)|below is)\b[^\n]*:[ \t]*$|^[^\n]*\b(?:with)?in\s+\d+\s+words\b[^\n]*:[ \t]*$")


SPEAKER = re.compile(r"#*\b(?:person|speaker)\s?\d+\b#*", re.I)


def clean(text):
    return SPEAKER.sub("Speaker", POINTER.sub(" ", CITE.sub("", PREAMBLE.sub(" ", text))))


def norm(x):
    return round(float(x), 6)


def values(text, pool=False):
    """all numbers in a string: digit runs (with a following scale word also scaled) and spelled cardinals"""
    out = set()
    low = text.lower()
    for m in NUM.finditer(low):
        s = m.group().replace(",", "")
        if s.count(".") > 1 or s in ("", "."):
            continue
        v = float(s)
        out.add(norm(v))
        if pool and "." in s:  # "11.20am" also gives 11 and 20, so a target "11:20am" matches
            out.update(norm(p) for p in s.split(".") if p)
        nxt = low[m.end():m.end() + 12].lstrip(" -")
        w = re.match(r"[a-z]+", nxt)
        if w and (w.group() in SCALE or w.group() in SCALE_ABBR):
            out.add(norm(v * SCALE.get(w.group(), SCALE_ABBR.get(w.group(), 1))))
    toks = [t for t in WORDS.findall(low)]
    total, cur, have = 0, 0, False
    for t in toks + ["<end>"]:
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


def mentions(doc):
    """[(text, label, values)] for quantity entities and stray digit runs that carry a value"""
    out, covered = [], []
    for e in doc.ents:
        if e.label_ in TYPES:
            v = values(e.text)
            covered.append((e.start_char, e.end_char))
            if v:
                out.append((e.text, e.label_, v))
    for m in NUM.finditer(doc.text):
        pre = doc.text[max(0, m.start() - 2):m.start()]
        if re.search(r"[A-Za-z]-?$", pre):  # part of a name or code ("COVID-19", "GPT-4"), not a quantity
            continue
        if not any(a <= m.start() < b for a, b in covered):
            v = values(m.group())
            if v:
                out.append((m.group(), "DIGITS", v))
    return out


def stratum(ms, pool):
    if not ms:
        return "none", 0
    miss = sum(1 for _, _, v in ms if not v <= pool)
    return ("not_in_set" if miss else "copied"), miss


plan, run = sqlite3.connect(TR / "plan.sqlite"), sqlite3.connect(TR / "run.sqlite")
src_of = dict(plan.execute("select sample_id, source_id from items"))
sset_of = {sid: json.loads(res).get("source_set", []) for sid, res in run.execute("select sample_id, result from annotations")}
nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])

import os
rows = [json.loads(l) for l in open(DATA, encoding="utf-8")][:int(os.environ.get("LIMIT", "0")) or None]
rows.sort(key=lambda x: src_of.get(x["id"], ""))
docs = nlp.pipe((clean(x["summary"]) for x in rows), batch_size=256)
cols = ["id", "genre", "faithful", "n_mentions", "mention_types", "I3_src", "I3_src_missing", "I3_doc", "I3_doc_missing"]
stats, examples = Counter(), defaultdict(list)
units_cache, whole_cache = {}, {}
with open(OUT / "i3_numbers.csv", "w", newline="", encoding="utf-8") as fo, \
        open(OUT / "i3_mentions.jsonl", "w", encoding="utf-8") as fm:
    w = csv.DictWriter(fo, fieldnames=cols)
    w.writeheader()
    for x, doc in zip(rows, docs):
        sid = x["id"]
        ms = mentions(doc)
        key = x["source_id"]
        if key not in whole_cache:
            whole_cache.clear(); whole_cache[key] = values("\n\n".join(x["sources"]), pool=True)
        row = {"id": sid, "genre": x["genre"], "faithful": int(x["faithful"] in (True, "True")), "n_mentions": len(ms),
               "mention_types": "|".join(sorted({l for _, l, _ in ms}))}
        row["I3_doc"], row["I3_doc_missing"] = stratum(ms, whole_cache[key])
        src = src_of.get(sid)
        if src and sset_of.get(sid):
            if src not in units_cache:
                units_cache.clear()
                units_cache[src] = {u["id"]: u for u in json.loads(plan.execute(
                    "select units_json from sources where source_id=?", (src,)).fetchone()[0])}
                by_id = units_cache[src]
            by_id = units_cache[src]
            ids = [i for i in sset_of[sid] if i in by_id]
            if ids:
                pool = values(" ".join(by_id[i]["text"] for i in ids), pool=True)
                row["I3_src"], row["I3_src_missing"] = stratum(ms, pool)
        w.writerow(row)
        fm.write(json.dumps({"id": sid, "mentions": [[t, l, sorted(v)] for t, l, v in ms]}, ensure_ascii=False) + "\n")
        stats[(x["genre"], row.get("I3_src"))] += 1
(OUT / "summary.json").write_text(json.dumps({f"{g}|{s}": n for (g, s), n in sorted(stats.items(), key=str)}, indent=1))
print("done", sum(stats.values()))
