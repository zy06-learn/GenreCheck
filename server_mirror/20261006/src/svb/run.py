"""Run one verifier configuration on a benchmark split; write scores, cost records and run metadata.

From the project root, inside the env named by the config:
  PYTHONPATH=src envs/main/bin/python -m svb.run --config minicheck-dbta --split dev --smoke --out results/smoke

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

from svb.common import (ROOT, SRC_BINS, TokenCounter, load_items, memory_snapshot, method_view,
                        smoke_subset, unique_parameters)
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


def score_with_fallback(verifier, views, record_meta):
    """Score a bin; on CUDA OOM retry item by item so only items that cannot fit are marked failed.
    The failed attempt stays inside the timed batch and the record is flagged (oom_fallback)."""
    try:
        return verifier.score(views)
    except oom_errors():
        import torch
        torch.cuda.empty_cache()
        record_meta["oom_fallback"] = True
        out = []
        for v in views:
            try:
                out += verifier.score([v])
            except oom_errors():
                torch.cuda.empty_cache()
                out.append({"score": None, "aux": {"error": "cuda OOM at batch size 1"}})
        return out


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
    out_dir = ROOT / args.out / args.config / args.split
    if (out_dir / "scores.jsonl").exists() and not args.overwrite:
        sys.exit(f"{out_dir} already has results; pass --overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ["scores.jsonl", "cost.jsonl", "meta.json"]:
        (out_dir / name).unlink(missing_ok=True)

    items = load_items(args.split)
    if args.smoke:
        items = smoke_subset(items)
    if args.limit:
        items = items[:args.limit]
    warm = [r for r in load_items("dev") if r["src_bin"] == "<=512"][:2]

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
                split=args.split, smoke=args.smoke, n_items=len(items), load_s=load_s,
                unique_parameters=unique_parameters(verifier.loaded()),
                assets=verifier.assets(), code_revisions={p: git_rev(p) for p in verifier.code_paths()},
                versions=versions(), host=socket.gethostname(), harness_sha256=harness_digest(),
                started_at_utc=datetime.now(timezone.utc).isoformat())

    verifier.score([method_view(r) for r in warm])  # warm-up, not timed

    run_id = f"{args.config}:{args.split}:{meta['started_at_utc']}"
    emit = jsonl_emitter(out_dir / "cost.jsonl")
    results = {}
    for _, name in SRC_BINS:
        batch = sorted((r for r in items if r["src_bin"] == name), key=lambda r: r["ref_tokens"]["sources"])
        if not batch:
            continue
        counter.reset()
        record_meta = {"src_bin": name, "per_model": None}
        try:
            with BatchCost(run_id=run_id, config_id=args.config, batch_id=name,
                           sample_ids=[r["id"] for r in batch], emit=emit, synchronize=sync,
                           reset_gpu_peak=reset_peak, memory_snapshot=memory_snapshot,
                           metadata=record_meta) as bc:
                out = score_with_fallback(verifier, [method_view(r) for r in batch], record_meta)
                assert len(out) == len(batch), f"{args.config} returned {len(out)} outputs for {len(batch)} items"
                bc.set_sample_statuses({r["id"]: "ok" if o["score"] is not None else "error"
                                        for r, o in zip(batch, out)})
                dec = sum(s["tokens"] for k, s in counter.stats.items() if k.endswith(".dec"))
                tot = counter.totals()
                bc.add_counts(model_forward_calls=tot["calls"], model_examples=tot["examples"],
                              model_input_tokens=tot["tokens"] - dec, model_output_tokens=dec,
                              padded_model_input_tokens=tot["padded_tokens"], **verifier.work_counts(out))
                record_meta["per_model"] = dict(counter.stats)
        except Exception as e:
            traceback.print_exc()
            out = [{"score": None, "aux": {"error": f"batch {type(e).__name__}: {e}"[:300]}} for _ in batch]
        for r, o in zip(batch, out):
            results[r["id"]] = o

    # Untimed diagnostics, e.g. how much of the source the method actually read.
    if hasattr(verifier, "coverage"):
        for r in items:
            results[r["id"]].setdefault("aux", {})["coverage"] = verifier.coverage(method_view(r))

    with open(out_dir / "scores.jsonl", "w") as f:
        for r in items:
            o = results[r["id"]]
            f.write(json.dumps(dict(id=r["id"], dataset=r["dataset"], split=r["split"], src_bin=r["src_bin"],
                                    sum_bin=r["sum_bin"], src_tokens=r["ref_tokens"]["sources"],
                                    sum_tokens=r["ref_tokens"]["summary"], faithful=r["faithful"],
                                    score=o["score"], aux=o.get("aux", {}))) + "\n")
    meta["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    meta["n_failed"] = sum(results[r["id"]]["score"] is None for r in items)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ["config", "n_items", "n_failed", "load_s", "unique_parameters"]}))


if __name__ == "__main__":
    main()
