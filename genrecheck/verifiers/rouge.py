"""Lexical baseline: ROUGE-L precision with the source as reference."""
from genrecheck.verifiers.base import Verifier


class RougeLPrecision(Verifier):
    """LCS length / target length (rouge-score package, stemming on)."""

    def load(self):
        from rouge_score import rouge_scorer
        self.scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    def score(self, items):
        return [{"score": self.scorer.score(r["source"], r["summary"])["rougeL"].precision, "aux": {}}
                for r in items]
