"""Claude judges through the Anthropic API (key from ANTHROPIC_API_KEY).

The API returns no token probabilities, so the judge is asked for the probability (0-100) that the target is
consistent with the document, in the same JSON object as its yes/no answer. Score = probability / 100. A reply
without a valid answer and probability is a failure. Spend is priced per call and stops at max_usd for the run.
"""
from genrecheck.verifiers.base import Verifier
from genrecheck.verifiers.llm_judge import DIRECT_PROMPT, MAIN_PROMPT, MAX_ANSWER_TOKENS, first_json, parse_label

CONF_PROMPT = MAIN_PROMPT[:-len("Answer:")].rstrip("\n") + (
    '\nAlso give, for each claim, the probability from 0 to 100 that it is consistent with the document, '
    'in the same JSON object under the key "probability": '
    '{{"[1]": ..., "[2]": ..., ..., "probability": {{"[1]": ..., "[2]": ..., ...}}}}.\n'
    "Answer:")
DIRECT_CONF_PROMPT = DIRECT_PROMPT.replace(
    "Answer with Yes or No.",
    'Answer in JSON as {{"answer": "yes" or "no", "probability": the probability from 0 to 100 that the '
    "summary is fully supported}}.")


def probability(value):
    try:
        p = float(str(value).strip(" %\"'"))
    except (TypeError, ValueError):
        return None
    return p / 100 if 0 <= p <= 100 else None


class ClaudeJudge(Verifier):
    """Main prompt plus the probability instruction; thinking off, default sampling."""
    PRICES = {"claude-sonnet-5-5": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00)}  # USD per million tokens
    # Sonnet 5.5 turns thinking off with "between_tools". Opus 5.5 has no such mode: it runs with adaptive thinking
    # at low effort and gets a larger output budget.
    REQUEST = {"claude-sonnet-5-5": {"thinking": {"type": "between_tools"}, "max_tokens": MAX_ANSWER_TOKENS},
               "claude-opus-5-5": {"thinking": {"type": "adaptive"}, "max_tokens": 4000,
                                   "extra_body": {"output_config": {"effort": "low"}}}}

    def __init__(self, model, max_workers=8, max_usd=10.0):
        self.model, self.max_workers, self.max_usd = model, max_workers, max_usd

    def load(self):
        import threading
        import anthropic
        self.anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=8)
        self.lock, self.spent = threading.Lock(), 0.0

    def prompt(self, r):
        return CONF_PROMPT.format(document=r["source"], claims=f"[1] {r['summary']}")

    def parse(self, text):
        """(label, probability); either is None when it is missing or invalid."""
        found = first_json(text)
        p = found[0].get("probability") if found else None
        return parse_label(text), probability(p.get("[1]", p.get("1"))) if isinstance(p, dict) else None

    def _call(self, r):
        aux = {}
        with self.lock:
            if self.spent >= self.max_usd:
                return {"score": None, "aux": {"error": f"budget cap ${self.max_usd} reached"}}
        try:
            resp = self.client.messages.create(model=self.model, **self.REQUEST[self.model],
                                               messages=[{"role": "user", "content": self.prompt(r)}])
        except (self.anthropic.APIStatusError, self.anthropic.APIConnectionError) as e:
            return {"score": None, "aux": {"error": f"api {type(e).__name__}: {e}"[:300]}}
        u = resp.usage
        price_in, price_out = self.PRICES[self.model]
        usd = (u.input_tokens * price_in + u.output_tokens * price_out) / 1e6
        with self.lock:
            self.spent += usd
        aux.update(input_tokens=u.input_tokens, output_tokens=u.output_tokens, usd=usd, stop_reason=resp.stop_reason)
        if resp.stop_reason == "refusal":
            return {"score": None, "aux": {**aux, "error": "refusal"}}
        text = "".join(b.text for b in resp.content if b.type == "text")
        label, p = self.parse(text)
        aux["reply"] = text[:500]
        if label is None or p is None:
            return {"score": None, "aux": {**aux, "error": "unparsed reply"}}
        return {"score": p, "aux": {**aux, "label": int(label)}}

    def score(self, items):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.max_workers) as pool:
            return list(pool.map(self._call, items))

    def work_counts(self, outputs):
        return {"verification_units": len(outputs)}


class ClaudeDirectJudge(ClaudeJudge):
    """Second prompt of the robustness check: the direct prompt with an answer and a probability."""

    def prompt(self, r):
        return DIRECT_CONF_PROMPT.format(source=r["source"], summary=r["summary"])

    def parse(self, text):
        found = first_json(text)
        if found is None:
            return None, None
        answer = str(found[0].get("answer", "")).strip().lower()
        return {"yes": True, "no": False}.get(answer), probability(found[0].get("probability"))
