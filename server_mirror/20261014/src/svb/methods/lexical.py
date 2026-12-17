"""Lexical verifiers: source-referenced ROUGE-L precision (main) and Newsroom extractive fragments."""
from svb.common import code_dir
from svb.methods.base import Verifier


class RougeLPrecision(Verifier):
    """ROUGE-L with the source as reference: LCS / summary length (rouge-score package, stemming on)."""

    def __init__(self, use_stemmer=True):
        self.use_stemmer = use_stemmer

    def load(self):
        from rouge_score import rouge_scorer
        self.scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=self.use_stemmer)

    def score(self, items):
        return [{"score": self.scorer.score(r["source"], r["summary"])["rougeL"].precision, "aux": {}}
                for r in items]


class NewsroomFragments(Verifier):
    """Extractive fragment coverage or density (Grusky et al. 2018), official lil-lab/newsroom code."""

    def __init__(self, metric):
        assert metric in ("coverage", "density")
        self.metric = metric
        self.path = code_dir("lil-lab__newsroom")

    def load(self):
        import importlib.util
        # Load fragments.py alone: the package __init__ also imports a pyrouge wrapper we do not use.
        spec = importlib.util.spec_from_file_location("newsroom_fragments", f"{self.path}/newsroom/analyze/fragments.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.Fragments = Fragments = module.Fragments
        Fragments._load_model()

    def score(self, items):
        out = []
        for r in items:
            f = self.Fragments(r["summary"], r["source"])
            out.append({"score": float(getattr(f, self.metric)()), "aux": {}})
        return out

    def code_paths(self):
        return [self.path]
