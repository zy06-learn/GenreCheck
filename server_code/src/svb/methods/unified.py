"""Unified evidence-unit x claim-unit protocol (2026-10-26).

Every verifier is used as a pair scorer s(evidence unit, claim). The claim is the item text (track A: the whole
summary; track S: one summary sentence), so the claim unit is chosen by the track. The source is cut into
evidence units that are identical for every backbone:

  sent    NLTK punkt sentences of each source document
  win128  whole sentences packed up to 128 cl100k tokens (never across documents; a longer sentence is its own unit)
  win384  same, up to 384 cl100k tokens (384 + a sentence claim fits the 512-token models)
  doc     the whole source as one unit (512-token models truncate it with their own rule; aux flags it)

Each (unit, claim) pair is scored by the base config's model, prompt and head on a one-unit pseudo item; a unit is
never longer than one base chunk, so the base's own chunking and aggregation do not apply. Item score = max over
units. aux keeps every unit's score, cl100k length and BM25 relevance to the claim, so top-k subsets and other
aggregations are derived offline without rerunning.
"""
import time

from svb.methods.evidence import _Wrapper, bm25

UNITS = ("sent", "doc")  # plus "win<N>" for any window size N (cl100k tokens)


class UnifiedEvidence(_Wrapper):
    def __init__(self, base, unit):
        assert unit in UNITS or (unit.startswith("win") and unit[3:].isdigit()), unit
        super().__init__(base)
        self.unit = unit

    def load(self):
        import tiktoken
        from nltk.tokenize.punkt import PunktTokenizer
        super().load()
        self.enc, self.punkt = tiktoken.get_encoding("cl100k_base"), PunktTokenizer("english")
        b = self.base
        # MiniCheck's score() loops item by item and FactCG's re-chunks units over 550 words; both official
        # batched pair inferences are used directly so that one unit is exactly one forward
        self.minicheck = type(b).__name__ == "MiniCheckEncoder"  # AlignScore's Inferencer also has inference_per_example
        self.factcg = hasattr(b, "inf") and hasattr(b.inf, "chunking_src")

    def units(self, r):
        if self.unit == "doc":
            return [r["source"]]
        out = []
        for doc in r["sources"]:
            sents = [s for s in self.punkt.tokenize(doc) if s.strip()]
            if self.unit == "sent":
                out += sents
                continue
            cap = int(self.unit[3:])
            cur, n = [], 0
            for s in sents:
                k = len(self.enc.encode(s))
                if cur and n + k > cap:
                    out.append(" ".join(cur))
                    cur, n = [], 0
                cur.append(s)
                n += k
            if cur:
                out.append(" ".join(cur))
        return out or [r["source"]]

    def _pairs(self, prem, hypo):
        if self.factcg:
            return [{"score": float(p), "aux": {}} for p in self.base.inf.inference(prem, hypo)]
        if self.minicheck:
            return [{"score": float(p), "aux": {}} for p in
                    self.base.inf.inference(prem, hypo)["support_prob_per_chunk"]]
        pseudo = [{"id": f"u{k}", "source": p, "sources": [p], "query": None, "summary": h}
                  for k, (p, h) in enumerate(zip(prem, hypo))]
        return self.base.score(pseudo)

    def score(self, items):
        t0 = time.perf_counter()
        owner, prem, hypo, meta = [], [], [], []
        for i, r in enumerate(items):
            us = self.units(r)
            rel = bm25(r["summary"], us)
            claim_tok = len(self.enc.encode(r["summary"]))
            for u, b in zip(us, rel):
                owner.append(i)
                prem.append(u)
                hypo.append(r["summary"])
                meta.append((len(self.enc.encode(u)), b, claim_tok))
        split_s = time.perf_counter() - t0
        res = self._pairs(prem, hypo)
        out = [{"score": None, "aux": {"unit": self.unit, "unit_scores": [], "unit_tokens": [], "unit_bm25": []}}
               for _ in items]
        for i, o, (ut, b, ct) in zip(owner, res, meta):
            a = out[i]["aux"]
            a["unit_scores"].append(o["score"])
            a["unit_tokens"].append(ut)
            a["unit_bm25"].append(round(b, 4))
            a["claim_tokens"] = ct
            ba = o.get("aux", {})
            if ba.get("error"):
                a.setdefault("unit_errors", []).append(ba["error"])
            for key in ("usd", "input_tokens", "output_tokens", "gen_tokens", "prompt_tokens"):  # base cost, summed
                if isinstance(ba.get(key), (int, float)):
                    a[key] = a.get(key, 0) + ba[key]
        for o in out:
            sc = o["aux"]["unit_scores"]
            o["score"] = max(sc) if sc and None not in sc else None
            if o["score"] is None:
                o["aux"]["error"] = "a unit failed"
            o["aux"]["n_units"] = len(sc)
            o["aux"]["over_480_tokens"] = sum(t + o["aux"].get("claim_tokens", 0) > 480 for t in o["aux"]["unit_tokens"])
            o["aux"]["split_s_batch"] = split_s
        return out

    def work_counts(self, outputs):
        return {"verification_units": sum(o["aux"].get("n_units", 0) for o in outputs)}
