"""Run one verifier configuration on a benchmark split; write scores, cost records and run metadata.

From the project root, inside the env named by the config:
  PYTHONPATH=src envs/main/bin/python -m svb.run --config minicheck-dbta --split dev --smoke --out results/smoke
  PYTHONPATH=src envs/main/bin/python -m svb.run --config minicheck-ft5 --track B --out results/tracks_20261014

--track A|B runs the annotation-track inputs (A: D + full S; B: D + target sentence) instead of a
benchmark_v1 split. Each source bin is split into chunks of --chunk items; every chunk is one timed batch and
its scores are appended as soon as it finishes, so --resume continues an interrupted run.

Timing protocol (docs/VERIFIER_PROTOCOL_DRAFT_ZH.md): model loading is timed separately; a warm-up on two
short dev items is not timed; each source-length bin is one timed batch (items sorted by length inside the
bin); coverage diagnostics are computed after all timed batches so they never enter the cost.
"""
import argparse
import hashlib
import importlib
import json
import platform
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from svb.common import (ROOT, SRC_BINS, TokenCounter, load_input, load_items, load_track, memory_snapshot, method_view,
                        parent_sample, smoke_subset, stratified_sample, unique_parameters)
from svb.configs import CONFIGS

sys.path.insert(0, str(ROOT / "scripts"))
from verifier_cost_records import BatchCost, jsonl_emitter  # noqa: E402  (shared with the cost audit)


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


def harness_digest():
    h = hashlib.sha256()
    for p in sorted((ROOT / "src/svb").rglob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--track", choices=["A", "B", "S"],
                    help="annotation-track inputs instead of --split (S = B + summary-only datasets split by punkt)")
    ap.add_argument("--input", help="jsonl of prepared items (id, parent_id, dataset, split, sources, summary, "
                                    "faithful, ref_tokens, level); each `level` is one timed batch, in file order")
    ap.add_argument("--levels", help="with --input: comma-separated levels to keep (default: all)")
    ap.add_argument("--datasets", help="comma-separated dataset names to keep (default: all)")
    ap.add_argument("--parents", type=int, help="E2 subset: N parent summaries per dataset (all their items)")
    ap.add_argument("--sample", type=int, help="pilot: up to N items per (dataset, source bin)")
    ap.add_argument("--chunk", type=int, default=500, help="items per timed batch inside a source bin")
    ap.add_argument("--resume", action="store_true",
                    help="skip items already scored in scores.jsonl; failed items are dropped and retried")
    ap.add_argument("--smoke", action="store_true", help="deterministic ~20-item subset covering all bins")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--set", action="append", default=[], help="override a param, e.g. batch_size=8")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.7,
                    help="cap on this process's CUDA allocations; GB10 memory is shared with the OS, so an "
                         "uncapped run can trigger the system OOM killer instead of a catchable CUDA OOM")
    args = ap.parse_args()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    except ImportError:
        pass

    cfg = CONFIGS[args.config]
    if cfg["status"] != "active":
        sys.exit(f"{args.config} is {cfg['status']}: {cfg.get('note', '')}")
    params = dict(cfg["params"])
    for kv in args.set:
        k, v = kv.split("=", 1)
        params[k] = json.loads(v)
    split = Path(args.input).stem if args.input else (args.track or args.split)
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

    if args.input:
        items = load_input(args.input)
        if args.levels:
            keep_levels = args.levels.split(",")
            items = [r for r in items if r["level"] in keep_levels]
    else:
        items = load_track(args.track) if args.track else load_items(args.split)
    if args.datasets:
        keep = set(args.datasets.split(","))
        unknown = keep - {r["dataset"] for r in items}
        if unknown:
            sys.exit(f"unknown datasets: {sorted(unknown)}")
        items = [r for r in items if r["dataset"] in keep]
    if args.parents:
        items = parent_sample(items, args.parents)
    if args.smoke:
        items = smoke_subset(items)
    if args.sample:
        items = stratified_sample(items, args.sample)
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
    meta = dict(config=args.config, family=cfg["family"], cls=cfg["cls"], params=params, env=cfg["env"],
                gpu_mem_fraction=args.gpu_mem_fraction,
                split=split, track=args.track, datasets=args.datasets, parents=args.parents, sample=args.sample, chunk=args.chunk,
                smoke=args.smoke,
                n_items=n_all, n_scored_this_segment=len(items), n_resumed=len(done), load_s=load_s,
                unique_parameters=unique_parameters(verifier.loaded()),
                assets=verifier.assets(), code_revisions={p: git_rev(p) for p in verifier.code_paths()},
                versions=versions(), host=socket.gethostname(), harness_sha256=harness_digest(),
                started_at_utc=datetime.now(timezone.utc).isoformat())

    verifier.score(WARMUP)  # warm-up, not timed

    run_id = f"{args.config}:{split}:{meta['started_at_utc']}"
    emit = jsonl_emitter(out_dir / "cost.jsonl")
    bin_names = (list(dict.fromkeys(r["src_bin"] for r in items)) if args.input
                 else [name for _, name in SRC_BINS])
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
                    f.write(json.dumps(dict(id=r["id"], parent_id=r.get("parent_id"), dataset=r["dataset"],
                                            split=r["split"], src_bin=r["src_bin"],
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
