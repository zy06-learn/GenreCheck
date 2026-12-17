"""RQ2 dimension I3 numerical reasoning, v3 (2026-12-09), following QuanTemp (Venktesh et al., SIGIR 2024). No API calls.

Per target of the 2026-11-16 core set:
  cleaning   = as in v2: generator preamble lines ("Here's the summary within 46 words:"), speaker placeholders
               ("Speaker 4", "#Person1#"), citation markers ("[2]") and source pointers ("passage 2") are removed
  segments   = QuanTemp quantity segmenter (Sec. 3.2, released code, CoreNLP constituency parse): every CD node, its least
               NP / NP-TMP ancestor, traversed; duplicates (two numbers in one phrase) kept once; numbers that are part
               of a name or code ("COVID-19": a CD right after a hyphen that follows a word) are dropped, as QuanTemp
               excludes "Covid-19"-like mentions
  has number = at least one segment (QuanTemp keeps claims with more than one segment for its dataset; here one is
               enough, because a single figure already has to be checked)
  type       = QuanTemp taxonomy (statistical / temporal / interval / comparison, Sec. 4.3) by the replicated SetFit
               classifier, applied to the cleaned target sentence, only for targets with a number
  relation   = each segment's numbers (CD tokens, normalised; "2.5 million" also 2500000) are looked up among the numbers
               of the source-set units (main) and of the whole source (robustness): none / copied (every segment
               found) / not_in_set (at least one segment not found)

Usage (project root, CoreNLP server on localhost:9000, CPU only):
  CUDA_VISIBLE_DEVICES="" envs/i3/bin/python scripts/rq2_i3_numbers_v3_20261209.py SETFIT_DIR OUT_DIR
"""
import csv, json, os, re, sqlite3, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from quantemp_quantity_segmenter import Segmenter

SETFIT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=False)
DATA = Path("data/benchmark_v2/natural_20261116.jsonl")
TR = Path("results/source_tracing_v51_20261116_full")
LIMIT = int(os.environ.get("LIMIT", "0")) or None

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
    return SPEAKER.sub("Speaker", POINTER.sub(" ", CITE.sub("", PREAMBLE.sub(" ", text)))).strip()


def norm(x):
    return round(float(x), 6)


def values(text, pool=False):  # as in v2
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


def segments(seg, text):
    """deduplicated segments, each as (segment text, numbers text); name/code numbers dropped"""
    try:
        trav = seg.segment(text)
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
        res.append((s, " ".join(nums)))
    return res


def relation(segs, pool):
    if not segs:
        return "none", 0
    miss = sum(1 for _, nums in segs if not values(nums) <= pool)
    return ("not_in_set" if miss else "copied"), miss


rows = [json.loads(l) for l in open(DATA, encoding="utf-8")][:LIMIT]
seg = Segmenter()
with ThreadPoolExecutor(16) as ex:
    segs = list(ex.map(lambda x: segments(seg, clean(x["summary"])), rows))
print("segmented", len(segs), "failed", sum(s is None for s in segs), flush=True)

from setfit import SetFitModel
model = SetFitModel.from_pretrained(str(SETFIT / "taxonomy_classifier"))
labels = json.load(open(SETFIT / "report.json"))["labels"]
need = [k for k, s in enumerate(segs) if s]
types = {}
if need:
    preds = model.predict([clean(rows[k]["summary"]) for k in need], batch_size=64)
    for k, p in zip(need, preds):
        types[k] = p if isinstance(p, str) else labels[int(p)]

plan, run = sqlite3.connect(TR / "plan.sqlite"), sqlite3.connect(TR / "run.sqlite")
src_of = dict(plan.execute("select sample_id, source_id from items"))
sset_of = {sid: json.loads(res).get("source_set", []) for sid, res in run.execute("select sample_id, result from annotations")}
order = sorted(range(len(rows)), key=lambda k: src_of.get(rows[k]["id"], ""))
cols = ["id", "genre", "faithful", "seg_status", "n_segments", "I3_has_num", "I3_type", "I3_src", "I3_src_missing", "I3_doc", "I3_doc_missing"]
units_cache, whole_cache, stats = {}, {}, Counter()
with open(OUT / "i3_numbers.csv", "w", newline="", encoding="utf-8") as fo, open(OUT / "i3_segments.jsonl", "w", encoding="utf-8") as fs:
    w = csv.DictWriter(fo, fieldnames=cols)
    w.writeheader()
    for k in order:
        x, sg = rows[k], segs[k]
        row = {"id": x["id"], "genre": x["genre"], "faithful": int(x["faithful"] in (True, "True"))}
        if sg is None:
            row["seg_status"] = "parse_failed"
            w.writerow(row); continue
        row.update(seg_status="ok", n_segments=len(sg), I3_has_num=int(bool(sg)), I3_type=types.get(k))
        if x["source_id"] not in whole_cache:
            whole_cache.clear(); whole_cache[x["source_id"]] = values("\n\n".join(x["sources"]), pool=True)
        row["I3_doc"], row["I3_doc_missing"] = relation(sg, whole_cache[x["source_id"]])
        src = src_of.get(x["id"])
        if src and sset_of.get(x["id"]):
            if src not in units_cache:
                units_cache.clear()
                units_cache[src] = {u["id"]: u for u in json.loads(plan.execute("select units_json from sources where source_id=?", (src,)).fetchone()[0])}
            by_id = units_cache[src]
            ids = [i for i in sset_of[x["id"]] if i in by_id]
            if ids:
                row["I3_src"], row["I3_src_missing"] = relation(sg, values(" ".join(by_id[i]["text"] for i in ids), pool=True))
        w.writerow(row)
        fs.write(json.dumps({"id": x["id"], "segments": sg}, ensure_ascii=False) + "\n")
        stats[(x["genre"], row.get("I3_src"), row.get("I3_type"))] += 1
(OUT / "summary.json").write_text(json.dumps({"targets": len(rows), "parse_failed": sum(s is None for s in segs),
                                              "has_number": len(need), "types": dict(Counter(types.values()))}, indent=1))
print("done", len(rows))
