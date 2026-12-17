"""Check that envs/main has working fused kernels on GB10, and how much they change Qwen3.5 prefill.

No benchmark data is read: inputs are random token ids. Output: logs/env_main/kernel_check.json.
"""
import glob
import importlib
import json
import time

import torch

ROOT = "~/projects/summary-verification-benchmark"
out = {"torch": torch.__version__, "cuda": torch.version.cuda,
       "capability": torch.cuda.get_device_capability()}
for m in ["transformers", "triton", "fla", "causal_conv1d", "flash_attn"]:
    try:
        out[m] = getattr(importlib.import_module(m), "__version__", "ok")
    except Exception as e:
        out[m] = f"MISSING: {type(e).__name__}: {e}"[:200]


def attempt(name, fn):
    try:
        out[name] = fn()
    except Exception as e:
        out[name] = f"FAILED: {type(e).__name__}: {e}"[:300]


def sdpa_flash():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    q = torch.randn(1, 16, 4096, 128, device="cuda", dtype=torch.bfloat16)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
    return "ok"


def flash_attn_func():
    from flash_attn import flash_attn_func as f
    q = torch.randn(1, 4096, 16, 256, device="cuda", dtype=torch.bfloat16)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), q.transpose(1, 2), q.transpose(1, 2), is_causal=True).transpose(1, 2)
    return {"max_abs_diff_vs_sdpa": (f(q, q, q, causal=True) - ref).abs().max().item()}


def qwen_fast_path():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    return bool(mq.is_fast_path_available)


attempt("sdpa_flash_backend", sdpa_flash)
attempt("flash_attn_func", flash_attn_func)
attempt("qwen3_5_fast_path", qwen_fast_path)


def qwen_prefill():
    from transformers import AutoModelForCausalLM
    path = glob.glob(f"{ROOT}/models/prepared/Qwen__Qwen3.5-0.8B/*/config.json")[0].rsplit("/", 1)[0]
    res = {"path": path}
    last = {}
    for impl in ["flash_attention_2", "sdpa"]:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                path, dtype=torch.bfloat16, attn_implementation=impl).cuda().eval()
        except Exception as e:
            res[impl] = f"LOAD FAILED: {type(e).__name__}: {e}"[:300]
            continue
        res[impl] = {"class": type(model).__name__}
        for n in [4096, 16384]:
            ids = torch.randint(1000, 20000, (1, n), device="cuda", generator=torch.Generator("cuda").manual_seed(0))
            with torch.no_grad():
                model(ids)  # warm-up
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                t = time.perf_counter()
                logits = model(ids, logits_to_keep=1).logits[0, -1].float()
                torch.cuda.synchronize()
            res[impl][f"prefill_{n}_s"] = round(time.perf_counter() - t, 4)
            res[impl][f"peak_mem_{n}_GB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            last.setdefault(n, {})[impl] = logits
        del model; torch.cuda.empty_cache()
    for n, d in last.items():
        if len(d) == 2:
            res[f"logit_max_abs_diff_{n}"] = (d["flash_attention_2"] - d["sdpa"]).abs().max().item()
    return res


attempt("qwen3_5_0.8B_prefill", qwen_prefill)
print(json.dumps(out, indent=1))
json.dump(out, open(f"{ROOT}/logs/env_main/kernel_check.json", "w"), indent=1)
