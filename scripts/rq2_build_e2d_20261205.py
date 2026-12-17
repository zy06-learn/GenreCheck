"""E2 with decontextualized passages (RQ2, L2 dispersion), 2026-12-05, user decisions:
- the moved passages are first rewritten to stand alone (Claude Haiku 5.5, SAFE prompt; checked by bidirectional
  entailment and the stand-alone test with Haiku and Qwen3.8-27B); the comparison of distances uses the rewritten
  passages in every condition, so the rewrite is held constant
- conditions: orig (natural text, reference), d_orig (rewritten passages in place; baseline), d_gathered, d_spread,
  d_control (rewritten passages in place; the same number of rewritten, size-matched non-source segments moved to
  the spread positions); whole documents (multi-document sources) are moved without rewriting, as in Lost in the
  Middle / Wan et al. 2025
- same base items, places, dummies, centre rule and spread (0.8) as the 2026-12-04 E2 build (helpers copied from it)
Modes (project root):
  plan  : python3 scripts/rq2_build_e2d_20261205.py plan E2_ITEMS OUT_DIR       -> OUT_DIR/rewrite_jobs.jsonl
  apply : python3 scripts/rq2_build_e2d_20261205.py apply E2_ITEMS OUT_DIR ACCEPTED_JSON
          ACCEPTED_JSON = {job_id: rewritten text} for the rewrites that passed every check -> OUT_DIR/e2d_items.jsonl
"""
import itertools, json, random, sqlite3, sys
from pathlib import Path

import tiktoken

MODE, E2_ITEMS, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
DATA = Path("data/benchmark_v2/natural_20261116.jsonl")
TR = Path("results/source_tracing_v51_20261116_full")
SEED, SPREAD = 20261204, 0.8
CTX_CHARS = 6000
OUT.mkdir(parents=True, exist_ok=True)
enc = tiktoken.get_encoding("cl100k_base")
tok = lambda s: len(enc.encode_ordinary(s))
plan, run = sqlite3.connect(TR / "plan.sqlite"), sqlite3.connect(TR / "run.sqlite")
src_of = dict(plan.execute("select sample_id, source_id from items"))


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



base_ids = [json.loads(l)["e2"]["base_id"] for l in open(E2_ITEMS, encoding="utf-8")
            if json.loads(l)["e2"]["condition"] == "orig"]
items = {}
for line in open(DATA, encoding="utf-8"):
    x = json.loads(line)
    items[x["id"]] = x


def layout(sid):
    """segments, place runs and dummies exactly as in the 2026-12-04 E2 build"""
    x = items[sid]
    a = json.loads(run.execute("select result from annotations where sample_id=?", (sid,)).fetchone()[0])
    U = units_of(sid)
    by_id = {u["id"]: u for u in U}
    pids = set(place_ids(a.get("facts", []), by_id))
    docs = sorted({by_id[i]["doc"] for i in pids})
    r = random.Random(f"{SEED}/{sid}")
    if len(docs) == 1:
        d = docs[0]
        segs = segments(x["sources"][d], [u for u in U if u["doc"] == d])
        mode = "segment"
    else:
        d = None
        segs = [(t, [u["id"] for u in U if u["doc"] == k]) for k, t in enumerate(x["sources"])]
        mode = "document"
    place_seg = {k for k, (_, ids) in enumerate(segs) if pids & set(ids)}
    place_runs = runs_of(place_seg)
    lens = [tok(s[0]) for s in segs]
    dummies = []
    if len(place_runs) >= 2:
        free = [k for k in range(len(segs)) if k not in place_seg and k - 1 not in place_seg and k + 1 not in place_seg]
        for z in [sum(lens[i] for i in run_) for run_ in place_runs]:
            cand = sorted((abs(lens[k] - z), r.random(), k) for k in free if k not in dummies)
            if cand:
                dummies.append(cand[0][2])
        if len(dummies) != len(place_runs):
            dummies = []
    return x, d, segs, mode, place_seg, place_runs, dummies


if MODE == "plan":
    n = 0
    with open(OUT / "rewrite_jobs.jsonl", "w", encoding="utf-8") as f:
        for sid in base_ids:
            x, d, segs, mode, place_seg, place_runs, dummies = layout(sid)
            if mode != "segment" or len(place_runs) < 2:
                continue
            for k in sorted(place_seg) + dummies:
                before = "".join(s[0] for s in segs[:k])[-CTX_CHARS:].strip()
                f.write(json.dumps({"job_id": f"{sid}|s{k}", "base_id": sid, "genre": x["genre"],
                                    "role": "place" if k in place_seg else "dummy", "text": segs[k][0].strip(),
                                    "context": before}, ensure_ascii=False) + "\n")
                n += 1
    print(json.dumps({"rewrite_jobs": n}))
    sys.exit(0)

accepted = json.loads(Path(sys.argv[4]).read_text())
out, stats = [], {"bases": 0, "no_rewrite_needed_documents": 0, "dropped_places": 0, "dropped_control": 0}


def emit(x, sid, cond, srcs, segs_order_info):
    n = tok("\n\n".join(srcs))
    y = dict(x)
    y.update(id=f"{sid}#e2d-{cond}", sources=srcs, ref_tokens={**x["ref_tokens"], "sources": n},
             e2={"base_id": sid, "condition": cond, **segs_order_info})
    out.append(y)


for sid in base_ids:
    x, d, segs, mode, place_seg, place_runs, dummies = layout(sid)
    stats["bases"] += 1
    emit(x, sid, "orig", list(x["sources"]), {"move_unit": mode, "n_places": len(place_runs)})
    if len(place_runs) < 2:
        continue
    if mode == "segment":
        need_p = [f"{sid}|s{k}" for k in sorted(place_seg)]
        need_d = [f"{sid}|s{k}" for k in dummies]
        if not all(j in accepted for j in need_p):
            stats["dropped_places"] += 1
            continue
        control_ok = bool(dummies) and all(j in accepted for j in need_d)
        stats["dropped_control"] += int(not control_ok)
        rw = lambda k, t: accepted[f"{sid}|s{k}"] + t[len(t.rstrip()):]  # keep the original trailing whitespace
        dsegs = [(rw(k, t), ids) if k in place_seg or (control_ok and k in dummies) else (t, ids)
                 for k, (t, ids) in enumerate(segs)]
    else:
        stats["no_rewrite_needed_documents"] += 1
        dsegs, control_ok = segs, bool(dummies)
    lens = [tok(s[0]) for s in dsegs]
    total = sum(lens)
    offs = list(itertools.accumulate([0] + lens))
    centre = sum((offs[r_[0]] + offs[r_[-1] + 1]) / 2 for r_ in place_runs) / len(place_runs)
    sizes = [sum(lens[i] for i in r_) for r_ in place_runs]
    orders = {"d_orig": list(range(len(dsegs))),
              "d_gathered": rearrange(dsegs, place_seg, place_runs, targets(centre, sizes, total, "gathered")),
              "d_spread": rearrange(dsegs, place_seg, place_runs, targets(centre, sizes, total, "spread"))}
    if control_ok:
        orders["d_control"] = rearrange(dsegs, set(dummies), [[k] for k in dummies],
                                        targets(centre, [lens[k] for k in dummies], total, "spread"))
    for cond, order in orders.items():
        if mode == "segment":
            srcs = list(x["sources"]); srcs[d] = join([dsegs[i][0] for i in order])
        else:
            srcs = [dsegs[i][0] for i in order]
        emit(x, sid, cond, srcs, {"move_unit": mode, "n_places": len(place_runs),
                                  "span_ratio": span_ratio(order, dsegs, place_seg),
                                  "rewritten_places": mode == "segment"})

with open(OUT / "e2d_items.jsonl", "w", encoding="utf-8") as f:
    for y in out:
        f.write(json.dumps(y, ensure_ascii=False) + "\n")
from collections import Counter
stats["variants_by_condition"] = dict(Counter(y["e2"]["condition"] for y in out))
stats["variants_by_genre_condition"] = {f"{g}|{c}": n for (g, c), n in sorted(Counter((y["genre"], y["e2"]["condition"]) for y in out).items())}
(OUT / "e2d_summary.json").write_text(json.dumps(stats, indent=1))
print(json.dumps({k: v for k, v in stats.items() if k != "variants_by_genre_condition"}))
