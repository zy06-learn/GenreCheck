"""Claude judge with a second prompt, for prompt sensitivity (2026-12-13, robustness check).

Same input, model, sampling and spend accounting as judge-claude-sonnet-5.5-conf; only the wording differs: the
DirectJudge prompt of the Qwen direct judge (whole target, "Is the summary fully supported by the source?") with
one instruction asking for the answer and the probability (0-100) that the summary is fully supported, as JSON.
Score = probability / 100. A reply without a valid answer and probability is a failure.
"""
import json
from svb.methods.llm_judge import PROMPT
from svb.methods.llm_judge_conf import ClaimsJudgeAPIConf

DIRECT_CONF_PROMPT = PROMPT.replace(
    "Answer with Yes or No.",
    "Answer in JSON as {{\"answer\": \"yes\" or \"no\", \"probability\": the probability from 0 to 100 that the "
    "summary is fully supported}}.")


def direct_prompt(r, sents):
    return DIRECT_CONF_PROMPT.format(source=r["source"], query="", summary=r["summary"])


def direct_output(text, sents, aux):
    aux.update(n_sentences=1, reply=text[:500])
    dec = json.JSONDecoder()
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        try:
            obj, _ = dec.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            a = str(obj.get("answer", "")).strip().lower()
            try:
                p = float(str(obj.get("probability")).strip(" %\"\x27"))
            except (TypeError, ValueError):
                break
            if a in ("yes", "no") and 0 <= p <= 100:
                aux["labels"], aux["probability"] = [int(a == "yes")], [p / 100]
                return {"score": p / 100, "aux": aux}
        break
    aux["error"] = "unparsed reply"
    return {"score": None, "aux": aux}


class DirectJudgeAPIConf(ClaimsJudgeAPIConf):
    def _call(self, r, sents):
        return self._call_with(r, sents, direct_prompt, direct_output)


class ClaimsJudgeAPIConfFrontier(ClaimsJudgeAPIConf):
    """The main Claude judge (AggreFact prompt + probability) with a frontier model, for a reference on the sample
    (2026-12-13). Only the price table is extended; prompt, parsing and spend accounting are unchanged."""
    PRICES = {**ClaimsJudgeAPIConf.PRICES, "claude-opus-5-5": ((4.00, 20.00), (4.00, 20.00))}
    # Opus 5.5 accepts neither thinking "disabled" nor "between_tools" (400); the lowest setting it offers is adaptive
    # thinking at effort "low", so this reference thinks briefly, unlike the Sonnet judge. Room for the thinking is
    # added to max_tokens.
    THINKING_OFF = {**ClaimsJudgeAPIConf.THINKING_OFF, "claude-opus-5-5": {"type": "adaptive"}}

    def load(self):
        super().load()
        create = self.client.messages.create
        self.client.messages.create = lambda **kw: create(**kw, extra_body={"output_config": {"effort": "low"}})

    @staticmethod
    def max_tokens_for(n):
        return 4000
