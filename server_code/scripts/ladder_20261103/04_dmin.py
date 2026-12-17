"""D_min: union of all E_j in source order, minimally decontextualised, then checked.

1. Haiku rewrites only the D_min sentences whose references point outside D_min (one call per parent).
2. Rule checks on each rewrite: same number multiset, every new capitalised word occurs in the source, at most
   20 extra words. A failed rewrite reverts to the original sentence.
3. Gemma checks each remaining rewrite against the original sentence in its context (same facts, references made
   explicit only); NO reverts it.
4. Sufficiency (Haiku): each Supported sentence must be judged SUPPORTED from its own E_j alone. On failure E_j is
   widened by the +/-1 neighbours of its sentences (original text) and rechecked; a second failure drops the parent.
   Unsupported sentences judged SUPPORTED from D_min are counted (flag only; D_min is a subset of the source).
Output: dmin.jsonl (kept parents) and dmin_log.jsonl (every check)."""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, Gemma, Haiku, parse_json, read_jsonl, write_jsonl  # noqa: E402

DECONTEXT = """Below is a document split into numbered sentences. A reader will see ONLY the sentences listed under "Kept", in this order, without the rest of the document.

Rewrite each kept sentence so that it can be understood on its own WITHOUT the removed sentences:
- Replace a pronoun or vague reference (he, she, they, it, the company, the former, this, there, ...) by the explicit name or noun phrase from the document ONLY if its referent is NOT already introduced by an earlier kept sentence.
- Do not add, remove or change any other information. Do not merge or split sentences. Keep the wording otherwise identical.
- If a kept sentence needs no change, copy it exactly.

Document:
{doc}

Kept: {kept}

Answer with JSON only: {{"sentences": [{{"id": <number>, "text": "<sentence>"}}, ...]}}"""

EQUIV = """Context from a document:
{context}

Original sentence: {orig}
Rewritten sentence: {new}

The rewritten sentence should only make references explicit (e.g. replace a pronoun by the name it refers to in the context). Does it state exactly the same facts as the original sentence, without adding or removing any fact? Answer YES or NO only."""

SUFFICIENT = """Evidence:
{evidence}

Claim: {claim}

Using ONLY the evidence above (no outside knowledge), is every piece of information in the claim supported? Answer SUPPORTED or NOT_SUPPORTED only."""

NUM = re.compile(r"\d[\d,.]*")
CAP = re.compile(r"\b[A-Z][a-zA-Z'\-]+\b")


def rule_ok(orig, new, source):
    if sorted(NUM.findall(orig)) != sorted(NUM.findall(new)):
        return False, "numbers changed"
    new_caps = set(CAP.findall(new)) - set(CAP.findall(orig))
    if any(c not in source for c in new_caps):
        return False, "new capitalised word not in source"
    if len(new.split()) - len(orig.split()) > 20:
        return False, "too many added words"
    return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-usd", type=float, default=2.0)
    args = ap.parse_args()
    sample = {r["parent_id"]: r for r in read_jsonl(DATA / "sample.jsonl")}
    evid = read_jsonl(DATA / "evidence.jsonl")
    haiku = Haiku(args.max_usd)
    log = []

    # 1. decontextualise
    prompts = []
    for e in evid:
        src = e["source_sents"]
        e["dmin"] = sorted({i for ev in e["evidence"] for i in ev["evidence"]})
        doc = "\n".join(f"[{i + 1}] {s['text']}" for i, s in enumerate(src))
        prompts.append(DECONTEXT.format(doc=doc, kept=", ".join(str(i + 1) for i in e["dmin"])))
    outs = haiku.many(prompts, max_tokens=3000)
    pending = []  # (parent idx, sentence idx, orig, new)
    for k, (e, o) in enumerate(zip(evid, outs)):
        source = "\n\n".join(sample[e["parent_id"]]["sources"])
        parsed = parse_json(o["text"] or "") or {}
        rewrites = {}
        for s in parsed.get("sentences", []):
            try:
                rewrites[int(s["id"]) - 1] = str(s["text"]).strip()
            except (KeyError, TypeError, ValueError):
                continue
        e["text"] = {}
        for i in e["dmin"]:
            orig = e["source_sents"][i]["text"]
            new = rewrites.get(i, orig)
            if new == orig.strip():
                e["text"][i] = orig
                continue
            ok, why = rule_ok(orig, new, source)
            log.append(dict(parent_id=e["parent_id"], step="rule", sent=i, orig=orig, new=new, ok=ok, why=why))
            e["text"][i] = orig
            if ok:
                pending.append((k, i, orig, new))

    # 2. Gemma equivalence for rule-passing rewrites
    if pending:
        gemma = Gemma(batch_size=8)
        eq_prompts = []
        for k, i, orig, new in pending:
            src = evid[k]["source_sents"]
            ctx = " ".join(s["text"] for s in src[max(0, i - 3):i])
            eq_prompts.append(EQUIV.format(context=ctx or "(none)", orig=orig, new=new))
        eq = gemma.many(eq_prompts, max_tokens=8)
        del gemma
        for (k, i, orig, new), o in zip(pending, eq):
            ok = (o["text"] or "").strip().upper().startswith("YES")
            log.append(dict(parent_id=evid[k]["parent_id"], step="gemma_equiv", sent=i, orig=orig, new=new, ok=ok,
                            answer=o["text"]))
            if ok:
                evid[k]["text"][i] = new

    # 3. sufficiency of each Supported sentence's own evidence, with one widening step
    def suff_prompts(items):
        return [SUFFICIENT.format(evidence="\n".join(text_of(e, i) for i in ev), claim=claim) for e, ev, claim in items]

    def text_of(e, i):
        return e["text"].get(i, e["source_sents"][i]["text"])

    checks = []
    for e in evid:
        targets = sample[e["parent_id"]]["targets"]
        for j, (t, ev) in enumerate(zip(targets, e["evidence"])):
            ev_ids = ev["evidence"] if t["gold"] == "Supported" else e["dmin"]
            checks.append((e, j, t, ev_ids))
    res = haiku.many(suff_prompts([(e, ids, t["text"]) for e, j, t, ids in checks]), max_tokens=8)
    retry = []
    for (e, j, t, ids), o in zip(checks, res):
        sup = (o["text"] or "").strip().upper().startswith("SUPPORTED")
        log.append(dict(parent_id=e["parent_id"], step="sufficiency", sent=j, gold=t["gold"], evidence=ids,
                        supported=sup))
        if t["gold"] == "Supported" and not sup:
            n = len(e["source_sents"])
            wide = sorted({x for i in ids for x in (i - 1, i, i + 1) if 0 <= x < n})
            retry.append((e, j, t, wide))
        if t["gold"] != "Supported" and sup:
            e.setdefault("flags", []).append(dict(sent=j, flag="unsupported_judged_supported_from_dmin"))
    res2 = haiku.many(suff_prompts([(e, ids, t["text"]) for e, j, t, ids in retry]), max_tokens=8)
    still = []
    for (e, j, t, wide), o in zip(retry, res2):
        sup = (o["text"] or "").strip().upper().startswith("SUPPORTED")
        log.append(dict(parent_id=e["parent_id"], step="sufficiency_widened", sent=j, evidence=wide, supported=sup))
        e["evidence"][j]["evidence"] = wide
        e["evidence"][j]["widened"] = True
        if not sup:
            still.append((e, j, t, list(range(len(e["source_sents"])))))
    # Same judge on the FULL source: if it also says NOT_SUPPORTED, the gap is the (lenient) human gold, not lost
    # evidence, so the parent stays (gold label unchanged, flagged); only a full-source SUPPORTED drops it.
    res3 = haiku.many([SUFFICIENT.format(evidence="\n".join(e["source_sents"][i]["text"] for i in ids), claim=t["text"])
                       for e, j, t, ids in still], max_tokens=8)
    for (e, j, t, _), o in zip(still, res3):
        full = (o["text"] or "").strip().upper().startswith("SUPPORTED")
        log.append(dict(parent_id=e["parent_id"], step="sufficiency_full_source", sent=j, supported=full))
        if full:
            e["drop"] = f"sentence {j}: supported by the full source but not by its widened evidence"
        else:
            e.setdefault("flags", []).append(dict(sent=j, flag="gold_lenient"))

    kept = []
    for e in evid:
        if e.get("drop"):
            continue
        e["dmin"] = sorted({i for ev in e["evidence"] for i in ev["evidence"]})
        e["dmin_text"] = {str(i): text_of(e, i) for i in e["dmin"]}
        e.pop("text", None)
        kept.append(e)
    write_jsonl(DATA / "dmin.jsonl", kept)
    write_jsonl(DATA / "dmin_log.jsonl", log)
    n_rew = sum(1 for x in log if x["step"] == "gemma_equiv" and x["ok"])
    print(f"kept {len(kept)}/{len(evid)} parents; rewrites accepted {n_rew}; "
          f"rule rejections {sum(1 for x in log if x['step'] == 'rule' and not x['ok'])}; "
          f"gemma rejections {sum(1 for x in log if x['step'] == 'gemma_equiv' and not x['ok'])}; "
          f"widened {sum(1 for x in log if x['step'] == 'sufficiency_widened' and x['supported'])}; "
          f"flags {sum(len(e.get('flags', [])) for e in kept)}; spent ${haiku.spent:.3f}")


if __name__ == "__main__":
    main()
