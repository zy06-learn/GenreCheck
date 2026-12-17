"""E2 evidence strategies around an unchanged base verifier (2026-10-21).

TopKEvidence (lossy): the source is cut into sentences (NLTK punkt, per source document); each is scored with
BM25 against the claim (the item text); the top k sentences, or the best sentences up to a cl100k token budget,
are kept in their original order and become the verifier's source. Selection time runs inside score() and is
therefore part of the timed batch.

EarlyExitChunks (lossless for the decision): for verifiers whose score is the max over source chunks (MiniCheck
encoders, FactCG), the official chunks are scored in descending BM25 order, `group` chunks per forward pass,
and scoring stops once the running max reaches tau. Above tau the full-document max is also above tau, so the
binary decision at tau equals the full run's; the reported score is the max over the chunks read (a lower bound
of the full score when it stopped early).
"""
import importlib
import math
import re
import time
from collections import Counter

from svb.methods.base import Verifier

WORD = re.compile(r"\w+")


def words(text):
    return WORD.findall(text.lower())


def bm25(query, docs, k1=1.5, b=0.75):
    """Okapi BM25 of query against each doc (a list of strings), idf from these docs only."""
    toks = [words(d) for d in docs]
    n = len(toks)
    avg = sum(map(len, toks)) / n if n else 0.0
    df = Counter(w for t in toks for w in set(t))
    q = set(words(query))
    out = []
    for t in toks:
        tf = Counter(t)
        s = 0.0
        for w in q:
            if tf[w]:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / (avg or 1)))
        out.append(s)
    return out


def build_base(config):
    from svb.configs import CONFIGS
    cfg = CONFIGS[config]
    module, cls = cfg["cls"].split(":")
    return getattr(importlib.import_module(module), cls)(**cfg["params"])


class _Wrapper(Verifier):
    def __init__(self, base):
        self.base_config = base

    def load(self):
        self.base = build_base(self.base_config)
        self.base.load()

    def modules(self):
        return self.base.modules()

    def loaded(self):
        return self.base.loaded()

    def assets(self):
        return self.base.assets()

    def code_paths(self):
        return self.base.code_paths()


class TopKEvidence(_Wrapper):
    def __init__(self, base, k=None, budget_tokens=None):
        assert (k is None) != (budget_tokens is None), "set exactly one of k / budget_tokens"
        super().__init__(base)
        self.k, self.budget = k, budget_tokens

    def load(self):
        import tiktoken
        from nltk.tokenize.punkt import PunktTokenizer
        super().load()
        self.enc, self.punkt = tiktoken.get_encoding("cl100k_base"), PunktTokenizer("english")

    def select(self, r):
        sents = [(d, s) for d, doc in enumerate(r["sources"]) for s in self.punkt.tokenize(doc) if s.strip()]
        if not sents:
            return r["source"], 0, 0, 0
        scores = bm25(r["summary"], [s for _, s in sents])
        order = sorted(range(len(sents)), key=lambda i: (-scores[i], i))
        if self.k is not None:
            keep = order[:self.k]
        else:
            keep, used = [], 0
            for i in order:
                n = len(self.enc.encode(sents[i][1]))
                if keep and used + n > self.budget:
                    break
                keep.append(i)
                used += n
        keep.sort()
        parts, prev = [], None
        for i in keep:  # adjacent sentences joined by a space, gaps and document breaks by a blank line
            sep = "" if prev is None else (" " if i == prev + 1 and sents[i][0] == sents[prev][0] else "\n\n")
            parts.append(sep + sents[i][1])
            prev = i
        evidence = "".join(parts)
        return evidence, len(keep), len(sents), len(self.enc.encode(evidence))

    def score(self, items):
        t0 = time.perf_counter()
        views, info = [], []
        for r in items:
            ev, n_keep, n_all, n_tok = self.select(r)
            views.append(dict(r, source=ev, sources=[ev]))
            info.append({"evidence_sents": n_keep, "source_sents": n_all, "evidence_tokens": n_tok})
        select_s = time.perf_counter() - t0
        out = self.base.score(views)
        for o, i in zip(out, info):
            o.setdefault("aux", {}).update(i, select_s_batch=select_s)
        return out

    def work_counts(self, outputs):
        return self.base.work_counts(outputs)


class EarlyExitChunks(_Wrapper):
    def __init__(self, base, tau=0.5, group=1):
        super().__init__(base)
        self.tau, self.group = tau, group

    def load(self):
        super().load()
        b = self.base
        if hasattr(b, "inf") and hasattr(b.inf, "inference_per_example"):  # MiniCheck encoders
            assert getattr(b, "granularity", "summary") == "summary"
            self.chunks = b._chunks
            self.pairs = lambda ch, claim: [float(x) for x in b.inf.inference(ch, [claim] * len(ch))
                                            ["support_prob_per_chunk"]]
        elif hasattr(b, "inf") and hasattr(b.inf, "chunking_src"):  # FactCG
            assert b.granularity == "summary"
            self.chunks = b.inf.chunking_src
            self.pairs = lambda ch, claim: [float(x) for x in b.inf.inference(ch, [claim] * len(ch))]
        else:
            raise ValueError(f"{self.base_config} is not a max-over-chunks verifier")

    def score(self, items):
        out = []
        for r in items:
            ch = self.chunks(r["source"]) or [r["source"]]
            rel = bm25(r["summary"], ch)
            order = sorted(range(len(ch)), key=lambda i: (-rel[i], i))
            best, read = -1.0, 0
            while read < len(order):
                batch = [ch[i] for i in order[read:read + self.group]]
                best = max(best, *self.pairs(batch, r["summary"]))
                read += len(batch)
                if best >= self.tau:
                    break
            out.append({"score": best, "aux": {"n_chunks": len(ch), "chunks_read": read,
                                                "stopped_early": read < len(ch)}})
        return out

    def work_counts(self, outputs):
        return {"source_chunks": sum(o["aux"]["chunks_read"] for o in outputs),
                "verification_units": sum(o["aux"]["chunks_read"] for o in outputs)}
