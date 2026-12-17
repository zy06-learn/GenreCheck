"""Claude judge with a continuous score (2026-11-25, user decision: "输出置信度让claude").

The Anthropic API returns no token probabilities, so the yes/no judge gives only 0/1 scores and no AUROC. This
variant keeps the LLM-AggreFact prompt of the other LLM judges verbatim and appends one instruction asking, in the
same JSON object, for the probability (0-100) that each claim is consistent with the document. Score = that
probability / 100 (higher = more faithful). The yes/no answer is kept in aux["labels"]. A reply without a valid
yes/no or a numeric probability for every claim is a failure, as for every other judge. Input and sampling are
unchanged (sources + target, thinking off, default sampling).
"""
from svb.methods.llm_judge import ClaimsJudgeAPI, CLAIMS_PROMPT, parse_claim_labels

CONF_SUFFIX = ('\nAlso give, for each claim, the probability from 0 to 100 that it is consistent with the document, '
               'in the same JSON object under the key "probability": '
               '{{"[1]": ..., "[2]": ..., ..., "probability": {{"[1]": ..., "[2]": ..., ...}}}}.\n'
               "Answer:")
CONF_PROMPT = CLAIMS_PROMPT[:-len("Answer:")].rstrip("\n") + CONF_SUFFIX


def conf_prompt(r, sents):
    claims = "\n".join(f"[{i}] {s}" for i, s in enumerate(sents, 1))
    return CONF_PROMPT.format(document=r["source"], claims=claims)


def parse_probabilities(text, n):
    """List of n floats in [0, 1] from obj["probability"], or None."""
    import json
    dec = json.JSONDecoder()
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        try:
            obj, _ = dec.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        p = obj.get("probability")
        if not isinstance(p, dict):
            return None
        out = []
        for i in range(1, n + 1):
            v = p.get(f"[{i}]", p.get(str(i)))
            try:
                v = float(str(v).strip(' %"\''))
            except (TypeError, ValueError):
                return None
            if not 0 <= v <= 100:
                return None
            out.append(v / 100)
        return out
    return None


def conf_output(text, sents, aux):
    labels = parse_claim_labels(text, len(sents))
    probs = parse_probabilities(text, len(sents))
    aux.update(n_sentences=len(sents), reply=text[:500])
    if labels is None or probs is None:
        aux["error"] = "unparsed reply"
        return {"score": None, "aux": aux}
    aux["labels"], aux["probability"] = [int(x) for x in labels], probs
    return {"score": sum(probs) / len(probs), "aux": aux}


class ClaimsJudgeAPIConf(ClaimsJudgeAPI):
    """ClaimsJudgeAPI with the probability instruction; spend accounting and failure handling unchanged."""
    def _call(self, r, sents):
        return self._call_with(r, sents, conf_prompt, conf_output)

    def _call_with(self, r, sents, prompt_fn, output_fn):
        aux = {}
        with self.lock:
            if self.spent >= self.max_usd:
                aux["error"] = f"budget cap ${self.max_usd} reached"
                return {"score": None, "aux": aux}
        try:
            resp = self.client.messages.create(
                model=self.model, max_tokens=self.max_tokens_for(len(sents)),
                thinking=self.THINKING_OFF.get(self.model, {"type": "disabled"}),
                messages=[{"role": "user", "content": prompt_fn(r, sents)}])
        except (self.anthropic.APIStatusError, self.anthropic.APIConnectionError) as e:
            aux["error"] = f"api {type(e).__name__}: {e}"[:300]
            return {"score": None, "aux": aux}
        u = resp.usage
        (pin, pout) = self.PRICES[self.model][u.input_tokens > 100_000]
        usd = (u.input_tokens * pin + u.output_tokens * pout) / 1e6
        with self.lock:
            self.spent += usd
        aux.update(input_tokens=u.input_tokens, output_tokens=u.output_tokens, usd=usd,
                   stop_reason=resp.stop_reason, request_id=resp._request_id)
        if resp.stop_reason == "refusal":
            aux.update(n_sentences=len(sents), error="refusal")
            return {"score": None, "aux": aux}
        text = "".join(b.text for b in resp.content if b.type == "text")
        return output_fn(text, sents, aux)

    @staticmethod
    def max_tokens_for(n):
        from svb.methods.llm_judge import max_answer_tokens
        return max_answer_tokens(n)
