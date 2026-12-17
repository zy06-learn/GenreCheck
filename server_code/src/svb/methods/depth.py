"""Depth budget L (2026-10-26): run a base verifier with only the first k = round(frac * L) transformer layers.

Training-free early exit: the base's own recipe, prompt and head are unchanged; layers above k are skipped and
the remaining stack's output goes to the same head (final norms kept where the architecture has one). Per-token
FLOPs of the backbone scale with k / L. Encoder-decoder MiniCheck cuts encoder and decoder by the same fraction.
"""
import torch.nn as nn

from svb.methods.evidence import _Wrapper


def _slice(stack, attr, k):
    layers = getattr(stack, attr)
    setattr(stack, attr, nn.ModuleList(list(layers)[:k]))
    return len(layers)


def truncate_hf(model, frac):
    """Keep the first round(frac * L) layers of a supported HF model in place; returns {stack: (kept, total)}."""
    kind = model.config.model_type
    out = {}
    keep = lambda n: max(1, round(frac * n))
    if kind == "albert":  # one shared layer applied num_hidden_layers times
        n = model.config.num_hidden_layers
        model.config.num_hidden_layers = keep(n)
        out["albert"] = (keep(n), n)
    elif kind in ("roberta", "bert", "deberta-v2"):
        enc = model.encoder if hasattr(model, "encoder") else model.base_model.encoder
        n = len(enc.layer)
        _slice(enc, "layer", keep(n))
        model.config.num_hidden_layers = keep(n)
        out[kind] = (keep(n), n)
    elif kind == "t5":
        for name in ("encoder", "decoder"):
            stack = getattr(model, name, None)
            if stack is None and name == "encoder" and hasattr(model, "transformer"):
                stack = model.transformer.encoder  # T5ForTokenClassification (HHEM)
            if stack is not None:
                n = len(stack.block)
                _slice(stack, "block", keep(n))
                out[name] = (keep(n), n)
    elif kind.startswith("qwen3_5"):
        cfg = model.config
        n = cfg.num_hidden_layers
        cfg.num_hidden_layers = keep(n)
        cfg.layer_types = list(cfg.layer_types)[:keep(n)]
        out["qwen3_5"] = (keep(n), n)
    else:
        raise ValueError(f"layer truncation not implemented for {kind}")
    return out


def backbone(base):
    """The HF model inside each E1 adapter."""
    if hasattr(base, "imager"):            # SummaC (Conv / ZS)
        return base.imager.model
    if hasattr(base, "inf"):
        m = base.inf.model
        return m.base_model if hasattr(m, "base_model") and type(m).__name__ == "BERTAlignModel" else m
    if hasattr(base, "model") and hasattr(base.model, "t5"):  # HHEM-2.1
        return base.model.t5
    if hasattr(base, "model"):             # local LLM judge
        return base.model
    raise ValueError(f"no local backbone in {type(base).__name__}")


class LayerKeep(_Wrapper):
    def __init__(self, base, frac):
        assert 0 < frac <= 1
        super().__init__(base)
        self.frac = frac

    def load(self):
        super().load()
        self.kept = truncate_hf(backbone(self.base), self.frac)

    def score(self, items):
        out = self.base.score(items)
        for o in out:
            o.setdefault("aux", {})["layers_kept"] = {k: list(v) for k, v in self.kept.items()}
        return out

    def work_counts(self, outputs):
        return self.base.work_counts(outputs)
