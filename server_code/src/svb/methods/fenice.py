"""FENICE with the official code (github.com/Babelscape/FENICE) and local weights; runs in envs/fenice
(transformers ~=4.38). Official defaults: T5 claim extractor, DeBERTa NLI aligned at sentence, sliding
paragraph and document level, coreference off unless use_coref.

FENICE builds its models inside every score_batch call and deletes them afterwards. They are loaded once in
load() and handed back on each construction with the per-call settings re-applied (batch_size, max_length,
deleted attributes restored), so model loading is timed once like every other verifier. A fresh FENICE object
per call keeps its id-prefix caches from leaking between batches.
"""
import functools
import math

from svb.common import code_dir, model_dir
from svb.methods.base import Verifier, seq2seq_modules, use_code

CODE = code_dir("Babelscape__FENICE")


def reuse(instance, restore=None):
    def factory(*args, **kwargs):
        for k, v in (restore or {}).items():
            setattr(instance, k, v)
        for k in ("batch_size", "max_length"):
            if k in kwargs:
                setattr(instance, k, kwargs[k])
        return instance
    return factory


class FENICEOfficial(Verifier):
    def __init__(self, use_coref=False):
        self.use_coref = use_coref

    def load(self):
        use_code(CODE)
        import metric.coreference_resolution.coreference_resolution as cr
        import metric.FENICE as fenice
        from metric.claim_extractor.claim_extractor import ClaimExtractor
        from metric.nli.nli_aligner import NLIAligner
        self.fenice = fenice
        self.paths = {"extractor": model_dir("Babelscape/t5-base-summarization-claim-extractor"),
                      "nli": model_dir("MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")}
        self.extractor = ClaimExtractor(model_name=self.paths["extractor"], device="cuda:0")
        self.nli = NLIAligner(model_name=self.paths["nli"], device="cuda:0")
        fenice.ClaimExtractor, fenice.NLIAligner = reuse(self.extractor), reuse(self.nli)
        self.coref = None
        if self.use_coref:
            self.paths["coref"] = model_dir("biu-nlp/f-coref")
            cr.FCoref = functools.partial(cr.FCoref, model_name_or_path=self.paths["coref"])
            self.coref = cr.CoreferenceResolution(pronouns_path=f"{CODE}/data/pronouns.txt", device="cuda:0")
            fenice.CoreferenceResolution = reuse(self.coref, restore={"model": self.coref.model})

    def score(self, items):
        metric = self.fenice.FENICE(use_coref=self.use_coref)
        preds = metric.score_batch([{"document": r["source"], "summary": r["summary"]} for r in items])
        out = []
        for p in preds:  # an empty claim list gives mean([]) = NaN in the official code; report it as a failure
            s, aux = float(p["score"]), {"n_claims": len(p["alignments"])}
            if not math.isfinite(s):
                s, aux["error"] = None, "no claims extracted (non-finite score)"
            out.append({"score": s, "aux": aux})
        return out

    def modules(self):
        mods = {**seq2seq_modules("extractor", self.extractor.model), "nli": self.nli.model}
        if self.coref is not None:
            mods["coref"] = self.coref.model.model
        return mods

    def loaded(self):
        return [self.extractor.model, self.nli.model] + ([self.coref.model.model] if self.coref else [])

    def assets(self):
        return list(self.paths.values())

    def code_paths(self):
        return [CODE]

    def work_counts(self, outputs):
        return {"generated_claims": sum(o["aux"]["n_claims"] for o in outputs)}
