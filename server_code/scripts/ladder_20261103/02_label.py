"""Evidence labelling with one judge (haiku | gemma). Output: data/ladder_20261103/labels_<judge>.jsonl with the
canonical source segmentation, the raw judge text and the parsed per-sentence verdict/evidence (1-based ids
converted to 0-based source sentence indices)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, Gemma, Haiku, label_prompt, parse_json, read_jsonl, segment_source, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=["haiku", "gemma"], required=True)
    ap.add_argument("--max-usd", type=float, default=3.0)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    sample = read_jsonl(DATA / "sample.jsonl")[:args.limit]
    prompts = []
    for r in sample:
        source = "\n\n".join(r["sources"])
        r["source_sents"] = [dict(start=s, end=e, text=t) for s, e, t in segment_source(source)]
        prompts.append(label_prompt([s["text"] for s in r["source_sents"]], [t["text"] for t in r["targets"]]))

    judge = Haiku(args.max_usd) if args.judge == "haiku" else Gemma()
    outs = judge.many(prompts, max_tokens=1500)

    rows = []
    for r, o in zip(sample, outs):
        parsed = parse_json(o["text"]) if o.get("text") else None
        per = {}
        if parsed and isinstance(parsed.get("sentences"), list):
            n_src = len(r["source_sents"])
            for s in parsed["sentences"]:
                try:
                    j = int(s["id"]) - 1
                    ev = sorted({int(e) - 1 for e in s.get("evidence", []) if 1 <= int(e) <= n_src})
                    per[j] = {"verdict": str(s["verdict"]).upper(), "evidence": ev}
                except (KeyError, TypeError, ValueError):
                    continue
        rows.append(dict(parent_id=r["parent_id"], judge=args.judge, source_sents=r["source_sents"],
                         raw=o, labels=[per.get(j) for j in range(len(r["targets"]))]))
    write_jsonl(DATA / f"labels_{args.judge}.jsonl", rows)
    ok = sum(all(x is not None for x in row["labels"]) for row in rows)
    spent = getattr(judge, "spent", 0.0)
    print(f"{args.judge}: {ok}/{len(rows)} parents fully parsed; spent ${spent:.3f}")


if __name__ == "__main__":
    main()
