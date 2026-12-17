"""Run ECSP decontextualisation (src/svb/ecsp.py) with one local LLM.

  --data choi-test   Choi et al. 2021 test split shipped in the ECSP repo; majority-DONE examples, refs =
                     the DONE annotators' sentences (calibration against the paper's Table 1 / A5)
  --data tracks-B    our sentence targets: sentence = target_text, context = the full summary S of its parent.
                     The source document D is never shown, so the rewrite can only use the summary's own content.

  PYTHONPATH=src envs/main/bin/python scripts/run_ecsp.py --data choi-test --llm Qwen/Qwen3.5-9B --limit 200 \
      --out results/ecsp_20261014/choi/qwen3.5-9b
"""
import argparse
import collections
import hashlib
import json
import time
from pathlib import Path

from svb.common import TRACKS, model_dir
from svb.ecsp import ECSP_CODE, HFChat, run_ecsp


def key(x):
    return hashlib.sha1(str(x).encode()).hexdigest()


def choi(limit):
    rows = [json.loads(line) for line in open(f"{ECSP_CODE}/decontext_dataset/decontext_test.jsonl")]
    out = []
    for r in rows:
        cats = collections.Counter(a["category"] for a in r["annotations"])
        if cats.most_common(1)[0][0] != "DONE":
            continue
        refs = [a["decontextualized_sentence"] for a in r["annotations"]
                if a["category"] == "DONE" and a["decontextualized_sentence"]]
        out.append(dict(id=str(r["example_id"]), sentence=r["original_sentence"], context=r["paragraph_text"],
                        references=refs))
    out.sort(key=lambda s: key(s["id"]))
    return out[:limit] if limit else out


def tracks_b(limit_parents):
    rows = [json.loads(line) for line in open(TRACKS / "inputs/sentence.jsonl")]
    parents = sorted({r["parent_id"] for r in rows}, key=key)
    if limit_parents:
        keep = set(parents[:limit_parents])
        rows = [r for r in rows if r["parent_id"] in keep]
    return [dict(id=r["target_id"], parent_id=r["parent_id"], dataset=r["dataset"], sentence=r["target_text"],
                 context=r["summary"]) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["choi-test", "tracks-B"], required=True)
    ap.add_argument("--llm", required=True, help="HF repo id resolved by model_dir")
    ap.add_argument("--limit", type=int, help="choi: examples; tracks-B: parent summaries")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--quant", choices=["fp8"], help="load-time FP8 weight quantisation (needed for 70B on GB10)")
    args = ap.parse_args()

    samples = choi(args.limit) if args.data == "choi-test" else tracks_b(args.limit)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chat_kwargs = {"enable_thinking": False} if "qwen" in args.llm.lower() else {}
    t0 = time.perf_counter()
    llm = HFChat(model_dir(args.llm), batch_size=args.batch_size, prefix_cache=not args.no_prefix_cache,
                 chat_kwargs=chat_kwargs, quant=args.quant)
    load_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    run_ecsp(samples, llm, log=lambda m: print(f"[{time.perf_counter() - t1:8.1f}s] {m}", flush=True))
    run_s = time.perf_counter() - t1
    with open(out / "samples.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    meta = dict(data=args.data, llm=args.llm, llm_path=model_dir(args.llm), n_samples=len(samples), load_s=load_s,
                run_s=run_s, prefix_cache=llm.prefix_cache, chat_kwargs=chat_kwargs, batch_size=args.batch_size,
                quant=args.quant,
                llm_stats=llm.stats, ecsp_code=ECSP_CODE,
                changed=sum(s["Explicated_sentence"] != s["sentence"] for s in samples),
                with_ambiguous=sum(bool(s["Ambi_edus_in_tgt_sent"]) for s in samples),
                target_not_located=sum(s["tgt_sentence_pos"] == -1 for s in samples),
                step4_unparsed=sum(r.find("Explicated Sentence:") < 0 for s in samples for r in s["raw_step4"]))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
