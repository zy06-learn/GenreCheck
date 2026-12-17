"""E2 (RQ2, L2 dispersion): move the needed places together or apart, nothing added or removed (2026-12-04).

Design (user decisions 2026-12-04; Long-PIBench, ACL Findings 2025; Same Task More Tokens; Lost in the Middle):
- base items: analysis set, traced, 2+ places (one place per fact, the tracing's rule), stratified genre x label
- conditions: orig; gathered (places adjacent, span 0); spread (places evenly over a span ratio of 0.8); control
  (places untouched, the same number of size-matched non-source segments moved to the spread positions)
- the centre of the places is kept at its original position (Long-PIBench randomises the start for the same
  purpose); places keep their original order
- moving unit: a sentence unit in prose; a whole turn with its speaker label in transcripts (moving a sentence alone
  would detach it from its speaker); when places lie in different documents, whole documents are moved
- text is re-joined exactly from the original segments; checks: same multiset of segments, token count within 1%,
  achieved span ratio
- outputs keep the natural-set schema; provenance in the "e2" field

Usage (project root): python3 scripts/rq2_build_e2_20261204.py DIM_CSV OUT_DIR [N_PER_GENRE]
"""
import csv, itertools, json, random, sqlite3, sys
from collections import defaultdict
from pathlib import Path

import tiktoken

DATA = Path("data/benchmark_v2/natural_20261116.jsonl")
TR = Path("results/source_tracing_v51_20261116_full")
DIM, OUT = Path(sys.argv[1]), Path(sys.argv[2])
N_PER_GENRE = int(sys.argv[3]) if len(sys.argv) > 3 else 150
SEED, SPREAD = 20261204, 0.8
OUT.mkdir(parents=True, exist_ok=False)
enc = tiktoken.get_encoding("cl100k_base")
tok = lambda s: len(enc.encode_ordinary(s))
plan, run = sqlite3.connect(TR / "plan.sqlite"), sqlite3.connect(TR / "run.sqlite")
src_of = dict(plan.execute("select sample_id, source_id from items"))
rng = random.Random(SEED)


def units_of(sid):
    return json.loads(plan.execute("select units_json from sources where source_id=?", (src_of[sid],)).fetchone()[0])


def blocks(ids, by_id):
    o = sorted((by_id[i]["doc"], by_id[i]["order"]) for i in ids)
    return sum(k == 0 or d != o[k - 1][0] or r != o[k - 1][1] + 1 for k, (d, r) in enumerate(o))


def place_ids(facts, by_id):
    opts = []
    for f in facts:
        us = [u for u in f.get("units", []) if u["id"] in by_id]
        if us:
            full = sorted({u["id"] for u in us if u.get("coverage") == "full"})
            opts.append([[i] for i in full] if full else [sorted({u["id"] for u in us})])
    if not opts:
        return []
    if len(list(itertools.islice(itertools.product(*opts), 4097))) > 4096:
        opts = [o[:1] for o in opts]
    best = min(((blocks(ids, by_id), sum(by_id[i]["tokens"] for i in ids), ids)
                for ids in (sorted({i for g in c for i in g}) for c in itertools.product(*opts))))
    return best[2]


def segments(doc_text, units):
    """split one document into consecutive segments that re-join exactly; a segment is a unit (prose) or a turn
    with its speaker label (transcripts); returns [(text, unit_ids)]"""
    us = sorted(units, key=lambda u: u["order"])
    transcript = any(u.get("turn") is not None and u.get("speaker") for u in us)
    groups = []
    for u in us:
        key = u["turn"] if transcript else u["order"]
        if groups and groups[-1][0] == key:
            groups[-1][1].append(u)
        else:
            groups.append((key, [u]))
    bounds = [0]
    for k in range(1, len(groups)):
        prev_end, start = groups[k - 1][1][-1]["end"], groups[k][1][0]["start"]
        gap = doc_text[prev_end:start]
        cut = prev_end + (gap.rfind("\n") + 1 if transcript and "\n" in gap else len(gap) - len(gap.lstrip()))
        bounds.append(cut)
    bounds.append(len(doc_text))
    return [(doc_text[bounds[k]:bounds[k + 1]], [u["id"] for u in groups[k][1]]) for k in range(len(groups))]


def join(seq):
    """re-join segments; a segment that lost its trailing separator by moving gets the document's separator"""
    sep = "\n" if sum(t.endswith("\n") for t in seq) >= len(seq) / 2 else " "
    out = []
    for k, t in enumerate(seq):
        if k < len(seq) - 1 and not t[-1:].isspace():
            t = t + sep
        if k == len(seq) - 1:
            t = t.rstrip()
        out.append(t)
    return "".join(out)


def rearrange(segs, is_place, mover, target_starts):
    """remove the mover segments (list of index runs) and re-insert each run so it starts near target_starts
    (token offsets in the final text), in order; returns new segment order"""
    lens = [tok(s[0]) for s in segs]
    moving = [i for run in mover for i in run]
    bg = [i for i in range(len(segs)) if i not in set(moving)]
    order, inserted = list(bg), 0
    for run, t in sorted(zip(mover, target_starts), key=lambda z: z[1]):
        acc, pos = 0, len(order)
        for k, i in enumerate(order):
            if acc >= t:
                pos = k
                break
            acc += lens[i]
        order[pos:pos] = run
        inserted += 1
    return order


def context(order, segs, moved):
    """each moved segment with its neighbours in the original and in the new order"""
    pos = {i: k for k, i in enumerate(order)}
    nb = lambda seq, k: (segs[seq[k - 1]][0].strip() if k > 0 else "", segs[seq[k + 1]][0].strip() if k + 1 < len(seq) else "")
    orig = list(range(len(segs)))
    out = []
    for i in moved:
        op, on = nb(orig, i)
        np_, nn = nb(order, pos[i])
        out.append({"text": segs[i][0].strip(), "orig_prev": op, "orig_next": on, "new_prev": np_, "new_next": nn})
    return out


def runs_of(idx):
    idx = sorted(idx)
    out = []
    for i in idx:
        if out and out[-1][-1] == i - 1:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def span_ratio(order, segs, place_set):
    lens = [tok(segs[i][0]) for i in order]
    flags = [i in place_set for i in order]
    pos = [k for k, f in enumerate(flags) if f]
    if not pos:
        return None
    first_end = pos[0]
    while first_end + 1 < len(flags) and flags[first_end + 1]:
        first_end += 1
    last_start = pos[-1]
    while last_start - 1 >= 0 and flags[last_start - 1]:
        last_start -= 1
    gap = sum(lens[first_end + 1:last_start]) if last_start > first_end else 0
    return gap / sum(lens)


def targets(centre, sizes, total, mode):
    """start offsets for the place runs: gathered = one block centred at `centre`; spread = evenly over SPREAD*total"""
    k = len(sizes)
    if mode == "gathered":
        g = sum(sizes)
        s0 = min(max(0, centre - g / 2), total - g)
        out, acc = [], s0
        for z in sizes:
            out.append(acc); acc += z
        return out
    width = SPREAD * total
    mids = [centre - width / 2 + j * width / (k - 1) for j in range(k)]
    shift = max(0 - (mids[0] - sizes[0] / 2), 0) - max((mids[-1] + sizes[-1] / 2) - total, 0)
    return [m + shift - z / 2 for m, z in zip(mids, sizes)]


dim = {r["id"]: r for r in csv.DictReader(open(DIM))}
items = {}
cells = defaultdict(list)
for line in open(DATA, encoding="utf-8"):
    x = json.loads(line)
    r = dim.get(x["id"])
    if not r or r["noncheckable"] == "1" or not r["L2a_places"] or int(r["L2a_places"]) < 2:
        continue
    items[x["id"]] = x
    cells[(x["genre"], bool(x["faithful"]))].append(x["id"])
base = []
for g in sorted({k[0] for k in cells}):
    neg, pos = sorted(cells[(g, False)]), sorted(cells[(g, True)])
    rng.shuffle(neg); rng.shuffle(pos)
    k_neg = min(len(neg), N_PER_GENRE // 2)
    base += neg[:k_neg] + pos[:N_PER_GENRE - k_neg]

out, checks = [], []
for sid in base:
    x = items[sid]
    a = json.loads(run.execute("select result from annotations where sample_id=?", (sid,)).fetchone()[0])
    U = units_of(sid)
    by_id = {u["id"]: u for u in U}
    pids = set(place_ids(a.get("facts", []), by_id))
    docs = sorted({by_id[i]["doc"] for i in pids})
    r = random.Random(f"{SEED}/{sid}")
    if len(docs) == 1:  # move segments inside the one document
        d = docs[0]
        segs = segments(x["sources"][d], [u for u in U if u["doc"] == d])
        unit_mode = "segment"
    else:  # move whole documents
        segs = [(t, [u["id"] for u in U if u["doc"] == k]) for k, t in enumerate(x["sources"])]
        unit_mode = "document"
    place_seg = {k for k, (_, ids) in enumerate(segs) if pids & set(ids)}
    place_runs = runs_of(place_seg)
    lens = [tok(s[0]) for s in segs]
    total = sum(lens)
    offs = list(itertools.accumulate([0] + lens))
    centre = sum((offs[run[0]] + offs[run[-1] + 1]) / 2 for run in place_runs) / len(place_runs)
    sizes = [sum(lens[i] for i in run) for run in place_runs]
    variants = {"orig": list(range(len(segs)))}
    if len(place_runs) >= 2:
        variants["gathered"] = rearrange(segs, place_seg, place_runs, targets(centre, sizes, total, "gathered"))
        variants["spread"] = rearrange(segs, place_seg, place_runs, targets(centre, sizes, total, "spread"))
        free = [k for k in range(len(segs)) if k not in place_seg and k - 1 not in place_seg and k + 1 not in place_seg]
        dummies = []
        for z in sizes:
            cand = sorted((abs(lens[k] - z), r.random(), k) for k in free if k not in dummies)
            if cand:
                dummies.append(cand[0][2])
        if len(dummies) == len(place_runs):
            dummy_runs = [[k] for k in dummies]
            dsz = [lens[k] for k in dummies]
            variants["control"] = rearrange(segs, set(dummies), dummy_runs, targets(centre, dsz, total, "spread"))
    for cond, order in variants.items():
        if unit_mode == "segment":
            d = docs[0]
            new_doc = join([segs[i][0] for i in order])
            srcs = list(x["sources"]); srcs[d] = new_doc
        else:
            srcs = [segs[i][0] for i in order]
        n = tok("\n\n".join(srcs))
        y = dict(x)
        y.update(id=f"{sid}#e2-{cond}", sources=srcs, ref_tokens={**x["ref_tokens"], "sources": n},
                 e2={"base_id": sid, "condition": cond, "move_unit": unit_mode, "n_places": len(place_runs),
                     "span_ratio_orig": span_ratio(variants["orig"], segs, place_seg),
                     "span_ratio": span_ratio(order, segs, place_seg),
                     "moved": [segs[i][0] for run in (place_runs if cond in ("gathered", "spread") else
                               ([[k] for k in dummies] if cond == "control" else [])) for i in run],
                     "moved_context": context(order, segs, [i for run in (place_runs if cond in ("gathered", "spread") else
                               ([[k] for k in dummies] if cond == "control" else [])) for i in run])})
        out.append(y)
        checks.append({"id": y["id"], "genre": x["genre"], "condition": cond, "move_unit": unit_mode,
                       "same_segments": sorted(segs[i][0].strip() for i in order) == sorted(s[0].strip() for s in segs),
                       "token_change": n / x["ref_tokens"]["sources"] - 1,
                       "span_ratio": y["e2"]["span_ratio"], "span_ratio_orig": y["e2"]["span_ratio_orig"]})

with open(OUT / "e2_items.jsonl", "w", encoding="utf-8") as f:
    for y in out:
        f.write(json.dumps(y, ensure_ascii=False) + "\n")
with open(OUT / "e2_checks.jsonl", "w", encoding="utf-8") as f:
    for c in checks:
        f.write(json.dumps(c) + "\n")
by = lambda cond: [c for c in checks if c["condition"] == cond]
mean = lambda v: sum(v) / len(v) if v else None
summ = {"base_items": len(base), "variants": len(out),
        "variants_by_condition": {c: len(by(c)) for c in ["orig", "gathered", "spread", "control"]},
        "move_unit": {m: sum(1 for c in by("orig") if c["move_unit"] == m) for m in ["segment", "document"]},
        "not_same_segments": sum(1 for c in checks if not c["same_segments"]),
        "token_change_over_1pct": sum(1 for c in checks if abs(c["token_change"]) > 0.01),
        "mean_span_ratio": {c: mean([z["span_ratio"] for z in by(c) if z["span_ratio"] is not None])
                            for c in ["orig", "gathered", "spread", "control"]},
        "seed": SEED, "spread": SPREAD}
(OUT / "e2_summary.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))
