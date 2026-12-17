"""Interface every verifier implements.

score(items) gets method views (id, source, sources, query, summary) and returns one dict per item:
{"score": float or None, "aux": {...}}. Higher score = more faithful. None means the item failed; the
reason goes to aux["error"]. Failed items are never filled with a default score.
"""
import sys


class Verifier:
    def load(self):
        raise NotImplementedError

    def score(self, items):
        raise NotImplementedError

    def modules(self):
        """name -> torch module whose forward calls are counted (suffix '.dec' = decoder side)."""
        return {}

    def loaded(self):
        """All loaded torch modules, for counting unique parameters (default: the watched modules)."""
        return list(self.modules().values())

    def assets(self):
        """Local weight directories used."""
        return []

    def code_paths(self):
        """Official code checkouts used (their git HEAD is recorded)."""
        return []

    def work_counts(self, outputs):
        """Method-level workload counters (names from verifier_cost_records.COUNTERS)."""
        return {}


def use_code(path):
    if path not in sys.path:
        sys.path.insert(0, path)


def seq2seq_modules(prefix, model):
    return {f"{prefix}.enc": model.get_encoder(), f"{prefix}.dec": model.get_decoder()}
