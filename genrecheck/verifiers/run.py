"""Run one verifier configuration on a verifier input file; write scores, cost records and run metadata.

  python -m genrecheck.verifiers.run --config alignscore-large --input data/benchmark/natural.jsonl --out results/runs
  python -m genrecheck.verifiers.run --config alignscore-large --input data/benchmark/natural.jsonl --out results/smoke --smoke

Outputs: OUT/<config>/<input name>/{scores.jsonl, cost.jsonl, meta.json}. --resume continues an interrupted run.

Timing protocol: model loading is timed separately; a warm-up on two texts outside the benchmark is not timed; every
genre x source-length level is cut into batches of --chunk items sorted by length, and each batch is timed as a
whole; coverage diagnostics are computed outside the timed batches.
"""
import argparse
import hashlib
import importlib
import json
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from genrecheck.common import ROOT, SRC_BINS, load_input
from genrecheck.verifiers.cost import BatchCost, jsonl_emitter
from genrecheck.verifiers.instrument import TokenCounter, memory_snapshot, unique_parameters
from genrecheck.verifiers.registry import CONFIGS


def cuda_hooks():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.synchronize, torch.cuda.reset_peak_memory_stats
    except ImportError:
        pass
    return None, None


def oom_errors():
    try:
        import torch
        return (torch.cuda.OutOfMemoryError,)
    except ImportError:
        return ()


def empty_cuda_cache():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def score_with_fallback(verifier, views, record_meta):
    """Score a bin; on any exception (CUDA OOM or an item the method cannot handle) retry item by item so only
    the items that still fail are marked failed. The failed attempt stays inside the timed batch and the record
    is flagged (oom_fallback / error_fallback)."""
    try:
        return verifier.score(views)
    except Exception as e:
        oom = isinstance(e, oom_errors())
        record_meta["oom_fallback" if oom else "error_fallback"] = True
        if not oom:
            traceback.print_exc()
        out = []
        for v in views:
            empty_cuda_cache()
            try:
                out += verifier.score([v])
            except Exception as e1:
                err = ("cuda OOM at batch size 1" if isinstance(e1, oom_errors())
                       else f"item {type(e1).__name__}: {e1}"[:300])
                out.append({"score": None, "aux": {"error": err}})
        return out


# Warm-up inputs outside every dataset, so no evaluated item is pre-computed (SummaC caches NLI images).
WARMUP = [{"id": f"warmup-{i}", "source": src, "sources": [src], "query": None, "summary": summ}
          for i, (src, summ) in enumerate([
              ("The council met on Monday. It approved a budget of five million dollars for road repairs.",
               "The council approved a road repair budget."),
              ("The museum opened a new wing in May. Visitors can see paintings from the 18th century.",
               "A new museum wing shows 18th-century paintings.")])]


def versions():
    out = {"python": platform.python_version()}
    for name in ["torch", "transformers", "flash_attn", "fla", "causal_conv1d", "numpy", "nltk", "spacy"]:
        try:
            out[name] = getattr(importlib.import_module(name), "__version__", "?")
        except Exception:
            pass
    try:
        import torch
        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name()
    except ImportError:
        pass
    return out


def git_rev(path):
    r = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def method_view(item):
    """What a verifier may see: no gold label, no dataset or genre."""
    return {"id": item["id"], "source": item["source"], "sources": item["sources"], "summary": item["summary"]}


def smoke_subset(items, per_bin=3, longest=2):
    """Deterministic smoke set: `per_bin` items per source-length bin by id hash, plus the longest items."""
    key = lambda r: hashlib.sha1(r["id"].encode()).hexdigest()
    chosen = []
    for _, name in SRC_BINS:
        chosen += sorted((r for r in items if r["src_bin"].split("|")[-1] == name), key=key)[:per_bin]
    ids = {r["id"] for r in chosen}
    chosen += [r for r in sorted(items, key=lambda r: -r["ref_tokens"]["sources"]) if r["id"] not in ids][:longest]
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=CONFIGS)
    ap.add_argument("--input", required=True, help="jsonl written by genrecheck.construction or genrecheck.edits")
    ap.add_argument("--chunk", type=int, default=500, help="items per timed batch inside a level")
    ap.add_argument("--resume", action="store_true",
                    help="skip items already scored in scores.jsonl; failed items are dropped and retried")
    ap.add_argument("--smoke", action="store_true", help="deterministic ~20-item subset covering all bins")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default="results/runs", help="output directory, relative to the project root")
    ap.add_argument("--set", action="append", default=[], help="override a param, e.g. batch_size=8")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.7,
                    help="cap on this process's CUDA allocations; on machines that share memory with the OS "
                         "an uncapped run can trigger the system OOM killer instead of a catchable CUDA OOM")
    args = ap.parse_args()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    except ImportError:
        pass

    cfg = CONFIGS[args.config]
    params = dict(cfg["params"])
    for kv in args.set:
        k, v = kv.split("=", 1)
        params[k] = json.loads(v)
    split = Path(args.input).stem
    out_dir = ROOT / args.out / args.config / split
    done, previous = set(), []
    if (out_dir / "scores.jsonl").exists() and args.resume:
        with open(out_dir / "scores.jsonl") as f:
            rows = [json.loads(line) for line in f]
        kept = [r for r in rows if r["score"] is not None]  # failed rows are rewritten away and retried
        done = {r["id"] for r in kept}
        if len(kept) < len(rows):
            with open(out_dir / "scores.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in kept)
        if (out_dir / "meta.json").exists():
            old = json.loads((out_dir / "meta.json").read_text())
            previous = old.pop("segments", []) + [old]
    elif (out_dir / "scores.jsonl").exists() and not args.overwrite:
        sys.exit(f"{out_dir} already has results; pass --overwrite or --resume")
    else:
        for name in ["scores.jsonl", "cost.jsonl", "meta.json"]:
            (out_dir / name).unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = load_input(args.input)
    if args.smoke:
        items = smoke_subset(items)
    if args.limit:
        items = items[:args.limit]
    n_all = len(items)
    items = [r for r in items if r["id"] not in done]

    module, cls = cfg["cls"].split(":")
    verifier = getattr(importlib.import_module(module), cls)(**params)
    sync, reset_peak = cuda_hooks()
    t0 = time.perf_counter()
    verifier.load()
    if sync:
        sync()
    load_s = time.perf_counter() - t0
    modules = verifier.modules()
    counter = TokenCounter()
    for name, m in modules.items():
        counter.watch(name, m)
    meta = dict(config=args.config, method=cfg["method"], cls=cfg["cls"], params=params,
                gpu_mem_fraction=args.gpu_mem_fraction,
                input=split, chunk=args.chunk, smoke=args.smoke,
                n_items=n_all, n_scored_this_segment=len(items), n_resumed=len(done), load_s=load_s,
                unique_parameters=unique_parameters(verifier.loaded()),
                assets=verifier.assets(), code_revisions={p: git_rev(p) for p in verifier.code_paths()},
                versions=versions(),
                started_at_utc=datetime.now(timezone.utc).isoformat())

    verifier.score(WARMUP)  # warm-up, not timed

    run_id = f"{args.config}:{split}:{meta['started_at_utc']}"
    emit = jsonl_emitter(out_dir / "cost.jsonl")
    bin_names = list(dict.fromkeys(r["src_bin"] for r in items))
    for name in bin_names:
        in_bin = sorted((r for r in items if r["src_bin"] == name), key=lambda r: r["ref_tokens"]["sources"])
        for k in range(0, len(in_bin), args.chunk):
            batch = in_bin[k:k + args.chunk]
            batch_id = f"{name}#{k // args.chunk}" + (f"@seg{len(previous)}" if previous else "")
            counter.reset()
            record_meta = {"src_bin": name, "per_model": None}
            try:
                with BatchCost(run_id=run_id, config_id=args.config, batch_id=batch_id,
                               sample_ids=[r["id"] for r in batch], emit=emit, synchronize=sync,
                               reset_gpu_peak=reset_peak, memory_snapshot=memory_snapshot,
                               metadata=record_meta) as bc:
                    out = score_with_fallback(verifier, [method_view(r) for r in batch], record_meta)
                    assert len(out) == len(batch), f"{args.config} returned {len(out)} outputs for {len(batch)} items"
                    bc.set_sample_statuses({r["id"]: "ok" if o["score"] is not None else "error"
                                            for r, o in zip(batch, out)})
                    try:  # bookkeeping must not discard scores that were already computed
                        dec = sum(s["tokens"] for k_, s in counter.stats.items() if k_.endswith(".dec"))
                        tot = counter.totals()
                        bc.add_counts(model_forward_calls=tot["calls"], model_examples=tot["examples"],
                                      model_input_tokens=tot["tokens"] - dec, model_output_tokens=dec,
                                      padded_model_input_tokens=tot["padded_tokens"], **verifier.work_counts(out))
                        record_meta["per_model"] = dict(counter.stats)
                    except Exception as e:
                        traceback.print_exc()
                        record_meta["count_error"] = f"{type(e).__name__}: {e}"[:300]
            except Exception as e:
                traceback.print_exc()
                out = [{"score": None, "aux": {"error": f"batch {type(e).__name__}: {e}"[:300]}} for _ in batch]
            # Untimed diagnostics, e.g. how much of the source the method actually read.
            if hasattr(verifier, "coverage"):
                for r, o in zip(batch, out):
                    o.setdefault("aux", {})["coverage"] = verifier.coverage(method_view(r))
            with open(out_dir / "scores.jsonl", "a") as f:
                for r, o in zip(batch, out):
                    f.write(json.dumps(dict(id=r["id"], dataset=r["dataset"], src_bin=r["src_bin"],
                                            sum_bin=r["sum_bin"], src_tokens=r["ref_tokens"]["sources"],
                                            sum_tokens=r["ref_tokens"]["summary"], faithful=r["faithful"],
                                            score=o["score"], aux=o.get("aux", {}))) + "\n")
            print(json.dumps({"config": args.config, "batch": batch_id, "n": len(batch),
                              "failed": sum(o["score"] is None for o in out)}), flush=True)

    meta["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    with open(out_dir / "scores.jsonl") as f:
        scored = [json.loads(line) for line in f]
    meta["n_written"] = len(scored)
    meta["n_failed"] = sum(r["score"] is None for r in scored)
    if previous:
        meta["segments"] = previous
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ["config", "n_items", "n_written", "n_failed", "load_s",
                                           "unique_parameters"]}))


if __name__ == "__main__":
    main()
