"""Forward-call and token counters, parameter counts and memory snapshots."""
import resource


class TokenCounter:
    """Counts forward calls and tokens per watched module via forward pre-hooks.

    `tokens` uses the attention mask when one is passed (non-padding tokens); `padded_tokens` is
    batch x length. Decoder steps of `generate` show up as calls with length 1.
    """

    def __init__(self):
        self.stats, self.handles = {}, []

    def watch(self, name, module):
        def hook(_, args, kwargs):
            ids = kwargs.get("input_ids", args[0] if args else None)
            if ids is None and kwargs.get("inputs_embeds") is not None:
                ids = kwargs["inputs_embeds"][..., 0]
            if ids is None or not hasattr(ids, "shape"):
                return
            n = ids.shape[-1]  # leading dims (batch, multiple-choice options) are all sequences
            b = ids.numel() // n if n else 0
            mask = kwargs.get("attention_mask")
            has_mask = mask is not None and tuple(mask.shape) == tuple(ids.shape)
            real = int(mask.sum()) if has_mask else b * n
            # sum of squared per-sequence lengths, for the attention term of analytic FLOPs
            sq = int((mask.reshape(-1, n).sum(-1).double() ** 2).sum()) if has_mask else b * n * n
            s = self.stats.setdefault(name, dict(calls=0, examples=0, tokens=0, padded_tokens=0,
                                                 sq_tokens=0, padded_sq_tokens=0))
            s["calls"] += 1
            s["examples"] += b
            s["tokens"] += real
            s["padded_tokens"] += b * n
            s["sq_tokens"] += sq
            s["padded_sq_tokens"] += b * n * n
        self.handles.append(module.register_forward_pre_hook(hook, with_kwargs=True))

    def reset(self):
        self.stats = {}

    def totals(self):
        t = dict(calls=0, examples=0, tokens=0, padded_tokens=0, sq_tokens=0, padded_sq_tokens=0)
        for s in self.stats.values():
            for k in t:
                t[k] += s.get(k, 0)
        return t


def unique_parameters(modules):
    """Distinct parameter elements over all loaded modules (shared tensors counted once, buffers excluded)."""
    seen, total = set(), 0
    for m in modules:
        for p in m.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total += p.numel()
    return total


def memory_snapshot():
    import psutil
    out = {"rss_bytes": psutil.Process().memory_info().rss,
           "maxrss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    try:
        import torch
        if torch.cuda.is_available():
            out.update(gpu_alloc_bytes=torch.cuda.memory_allocated(),
                       gpu_peak_alloc_bytes=torch.cuda.max_memory_allocated(),
                       gpu_reserved_bytes=torch.cuda.memory_reserved(),
                       gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except ImportError:
        pass
    return out
