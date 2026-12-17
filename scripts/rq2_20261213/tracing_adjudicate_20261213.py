"""Adjudicate the units on which two tracing runs disagree (2026-12-13), with Claude Opus 5.5 as a third reader.

For every target that both runs traced (non-empty source set in each), the units listed by only one run, plus up to
5 units listed by both (calibration), are shown to Opus in one request per target, in shuffled order and without
saying which run listed them. Each unit comes with its neighbouring units as context. Opus answers, for each unit,
whether it states any part of the information in the target (supporting or contradicting it). A target with more
than CAP disputed units is capped by a seeded random sample (the sampling share is recorded per unit).

Usage (project root, key in the environment):
  python3 scripts/tracing_adjudicate_20261213.py RUN_A RUN_B OUT_DIR BUDGET_USD [--smoke]
Outputs: OUT_DIR/requests.jsonl, OUT_DIR/answers.jsonl (one row per unit), OUT_DIR/spend.json, OUT_DIR/done.json
"""
import json, random, re, sqlite3, sys, time
from pathlib import Path

A_DIR, B_DIR, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
BUDGET, SMOKE = float(sys.argv[4]), "--smoke" in sys.argv
MODEL, PRICE = "claude-opus-5-5", (2.00, 10.00)  # batch $/MTok (half of 4 / 20)
CAP, N_SHARED, SEED = 40, 5, 20261213
OUT.mkdir(parents=True, exist_ok=False)


def ann(run):
    con = sqlite3.connect(run / "run.sqlite")
    return {s: json.loads(r) for s, r in con.execute("select sample_id, result from annotations")}


A, B = ann(A_DIR), ann(B_DIR)
plan = sqlite3.connect(B_DIR / "plan.sqlite")
items = {s: (src, json.loads(j)) for s, src, j in plan.execute("select sample_id, source_id, item_json from items")}
units_cache = {}


def units(src):
    if src not in units_cache:
        units_cache[src] = json.loads(plan.execute("select units_json from sources where source_id=?", (src,)).fetchone()[0])
    return units_cache[src]


PROMPT = """You will read a target sentence from a model-written text and numbered passages from its source. For each numbered passage, decide whether the passage itself states any part of the information in the target sentence, whether it supports or contradicts it. Context lines in brackets are only there to help you read the passage; judge the passage, not the context. A passage that only mentions the same person or topic without stating any of the target's information is "no".
{prefix}
Target sentence: {target}

{passages}

Answer with one JSON object mapping each passage number to "yes" or "no", e.g. {{"1": "yes", "2": "no"}}, and nothing else."""


def build():
    rnd = random.Random(SEED)
    reqs, meta = [], []
    ids = sorted(i for i in B if i in A and not i.startswith("d7/") and i in items)
    for i in ids:
        a, b = set(A[i].get("source_set") or []), set(B[i].get("source_set") or [])
        if not a or not b:
            continue
        src, it = items[i]
        us = units(src); pos = {u["id"]: k for k, u in enumerate(us)}
        only = sorted((a ^ b) & set(pos)); share = 1.0
        if len(only) > CAP:
            share = CAP / len(only); only = sorted(rnd.sample(only, CAP))
        both = sorted(a & b & set(pos)); both = sorted(rnd.sample(both, min(N_SHARED, len(both))))
        cand = only + both; rnd.shuffle(cand)
        if not cand:
            continue
        lines = []
        for n, uid in enumerate(cand, 1):
            k = pos[uid]
            def t(j):
                u = us[j]; return (f"{u['speaker']}: " if u.get("speaker") else "") + u["text"]
            ctx_b = f"[before: {t(k - 1)}]\n" if k > 0 and us[k - 1]["doc"] == us[k]["doc"] else ""
            ctx_a = f"\n[after: {t(k + 1)}]" if k + 1 < len(us) and us[k + 1]["doc"] == us[k]["doc"] else ""
            lines.append(f"Passage {n}:\n{ctx_b}>>> {t(k)}{ctx_a}")
            meta.append({"req": len(reqs), "sample_id": i, "n": n, "unit": uid, "in_a": uid in a, "in_b": uid in b,
                         "share": share if (uid in a) != (uid in b) else min(N_SHARED, len(a & b)) / max(1, len(a & b))})
        prefix = f"\nEarlier text of the same output (context only): {it['output_prefix']}\n" if it.get("output_prefix") else ""
        body = PROMPT.format(prefix=prefix, target=it["target_text"], passages="\n\n".join(lines))
        reqs.append({"custom_id": f"r{len(reqs)}", "params": {"model": MODEL, "max_tokens": 3000,
                     "messages": [{"role": "user", "content": body}]}})
    return reqs, meta


def parse(text, n):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    return {k: (str(d.get(str(k), "")).strip().lower() if str(d.get(str(k), "")).strip().lower() in ("yes", "no") else None)
            for k in range(1, n + 1)}


def main():
    import anthropic
    reqs, meta = build()
    if SMOKE:
        reqs = reqs[:2]; meta = [m for m in meta if m["req"] < 2]
    (OUT / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs))
    est_in = sum(len(r["params"]["messages"][0]["content"]) for r in reqs) / 3.5
    est = (est_in * PRICE[0] + len(reqs) * 3000 * PRICE[1]) / 1e6
    print(json.dumps({"requests": len(reqs), "units": len(meta), "upper_estimate_usd": round(est, 2)}), flush=True)
    assert est <= BUDGET, f"upper estimate ${est:.2f} above budget ${BUDGET}"
    client = anthropic.Anthropic(max_retries=8, timeout=120)
    batch = client.messages.batches.create(requests=reqs)
    (OUT / "batch_id.txt").write_text(batch.id)
    print("submitted", batch.id, flush=True)
    while True:
        try:
            batch = client.messages.batches.retrieve(batch.id)
        except anthropic.APIConnectionError:
            time.sleep(60); continue
        if batch.processing_status == "ended":
            break
        print(time.strftime("%H:%M:%S"), batch.request_counts.model_dump(), flush=True); time.sleep(60)
    res, tin, tout = {}, 0, 0
    for r in client.messages.batches.results(batch.id):
        if r.result.type == "succeeded":
            msg = r.result.message
            tin += msg.usage.input_tokens; tout += msg.usage.output_tokens
            res[r.custom_id] = "".join(b.text for b in msg.content if b.type == "text")
        else:
            res[r.custom_id] = None
    by_req = {}
    for m in meta:
        by_req.setdefault(m["req"], []).append(m)
    with open(OUT / "answers.jsonl", "w") as f:
        for q, ms in by_req.items():
            text = res.get(f"r{q}")
            ans = parse(text, len(ms)) if text else {}
            for m in ms:
                f.write(json.dumps({**m, "answer": ans.get(m["n"])}) + "\n")
    usd = (tin * PRICE[0] + tout * PRICE[1]) / 1e6
    (OUT / "spend.json").write_text(json.dumps({"input_tokens": tin, "output_tokens": tout, "usd": usd,
                                                "failed_requests": sum(v is None for v in res.values())}))
    (OUT / "done.json").write_text(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "batch": batch.id}))
    print("done", round(usd, 2), flush=True)


main()
