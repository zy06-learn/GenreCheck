"""Direct LLM judge in PyTorch: one forward pass, score = log P(Yes) - log P(No) at the answer position
(the log-odds keeps ranking resolution where confident models saturate P(Yes) to exactly 0 or 1).

Thinking is disabled through the chat template; no text is generated. Prompts are processed shortest
first in left-padded batches capped by both sequence count and padded tokens.
"""
from svb.common import model_dir
from svb.methods.base import Verifier

PROMPT = ("Decide whether the summary is faithful to the source: every piece of information in the summary "
          "must be supported by the source. Information that is contradicted by the source or cannot be "
          "verified from it makes the summary unfaithful.\n\n"
          "Source:\n{source}\n\n{query}Summary:\n{summary}\n\n"
          "Is the summary fully supported by the source? Answer with Yes or No.")


class DirectJudge(Verifier):
    """with_query=False (default since 2026-11-23, user decision): the judge sees only the source and the target,
    the same input as every other verifier. with_query=True reproduces the earlier runs that added the question
    or topic as a "Query:" block."""

    def __init__(self, repo, rev=None, batch_size=8, max_batch_tokens=65536, attn="flash_attention_2",
                 with_query=False):
        self.repo, self.rev, self.with_query = repo, rev, with_query
        self.batch_size, self.max_batch_tokens, self.attn = batch_size, max_batch_tokens, attn

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.path = model_dir(self.repo, self.rev)
        self.tok = AutoTokenizer.from_pretrained(self.path)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.path, dtype=torch.bfloat16, attn_implementation=self.attn).cuda().eval()
        self.label_ids = []
        for word in ("Yes", "No"):
            ids = self.tok.encode(word, add_special_tokens=False)
            assert len(ids) == 1, (word, ids)
            self.label_ids += ids
        # bf16 logits near |20| are spaced 0.125 apart, which turns the score into a few discrete values
        # (many AUROC ties). The two label logits are therefore recomputed in fp32 from the last hidden state.
        assert getattr(self.model.lm_head, "bias", None) is None
        self.label_rows = self.model.lm_head.weight[self.label_ids].float()

    def prompt(self, r):
        query = f"Query:\n{r['query']}\n\n" if self.with_query and r.get("query") else ""
        text = PROMPT.format(source=r["source"], query=query, summary=r["summary"])
        return self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)

    def _forward(self, seqs):
        torch = self.torch
        n = max(map(len, seqs))
        pad = self.tok.pad_token_id
        ids = torch.tensor([[pad] * (n - len(s)) + s for s in seqs], device="cuda")
        mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs], device="cuda")
        with torch.no_grad():
            h = self.model.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, -1, :]
            pair = h.float() @ self.label_rows.T
            score = pair[:, 0] - pair[:, 1]
            mass = self.model.lm_head(h).float().softmax(-1)[:, self.label_ids].sum(-1)  # diagnostic only
        return score.tolist(), mass.tolist()

    def score(self, items):
        seqs = [self.tok(self.prompt(r), add_special_tokens=False)["input_ids"] for r in items]
        out = [None] * len(items)
        order = sorted(range(len(items)), key=lambda i: len(seqs[i]))
        batches, cur = [], []
        for i in order:
            if cur and (len(cur) >= self.batch_size or (len(cur) + 1) * len(seqs[i]) > self.max_batch_tokens):
                batches.append(cur)
                cur = []
            cur.append(i)
        batches += [cur] if cur else []
        for batch in batches:
            try:
                scores, mass = self._forward([seqs[i] for i in batch])
            except self.torch.cuda.OutOfMemoryError:
                self.torch.cuda.empty_cache()
                scores, mass = [], []
                for i in batch:  # retry one by one; still-failing items are reported, not scored
                    try:
                        s, m = self._forward([seqs[i]])
                        scores += s
                        mass += m
                    except self.torch.cuda.OutOfMemoryError:
                        self.torch.cuda.empty_cache()
                        scores.append(None)
                        mass.append(None)
            for i, s, m in zip(batch, scores, mass):
                aux = {"prompt_tokens": len(seqs[i]), "label_mass": m}
                if s is None:
                    aux["error"] = "cuda OOM at batch size 1"
                out[i] = {"score": s, "aux": aux}
        return out

    def modules(self):
        return {"llm": self.model.model}

    def loaded(self):
        return [self.model]

    def assets(self):
        return [self.path]

    def work_counts(self, outputs):
        return {"verification_units": len(outputs)}


# ---------------------------------------------------------------- unified claims judge
# Shared by every LLM judge (local and API) so they differ only in the model. Prompt: MiniCheck / LLM-AggreFact
# "GPT4-Full" (Tang, Laban & Durrett, EMNLP 2024, Table 28), verbatim; all summary sentences go in one call.
# Adapter choices (the paper does not print them): NLTK sentences rendered one per line as "[i] sentence".
# Score = share of sentences judged "yes" (higher = more faithful); a reply missing any index is a failure.
# Output budget (same for every judge): models sometimes reason in text before the JSON, so allow for it.
def max_answer_tokens(n_sentences):
    return 64 * n_sentences + 2048



CLAIMS_PROMPT = (
    "Determine whether each of the provided claims are consistent with the corresponding document. Consistency in "
    "this context implies that all information presented in a claim is substantiated by the document. If not, it "
    "should be considered inconsistent.\n"
    "Document: {document}\n"
    "Claims: {claims}\n"
    "Claims are displayed with sentence indices. Please evaluate each claim's consistency with the document by "
    'responding with either "yes" or "no" in the JSON format: {{"[1]": ..., "[2]": ..., ...}}.\n'
    "Answer:")


def claim_sentences(summary):
    import nltk
    return [s for s in nltk.sent_tokenize(summary) if s.strip()] or [summary]


def judge_claims(r, mode):
    """'split': the summary's NLTK sentences, judged in one call; 'whole': the item text as a single claim
    (E1 whole-summary mode, and every sentence-mode target)."""
    assert mode in ("split", "whole"), mode
    return claim_sentences(r["summary"]) if mode == "split" else [r["summary"]]


def claims_prompt(r, sents):
    claims = "\n".join(f"[{i}] {s}" for i, s in enumerate(sents, 1))
    return CLAIMS_PROMPT.format(document=r["source"], claims=claims)


def parse_claim_labels(text, n):
    """List of n booleans (True = yes), or None when the reply does not label every index."""
    import json
    obj, dec = None, json.JSONDecoder()
    for start in (i for i, ch in enumerate(text) if ch == "{"):  # first complete JSON object; any text after it
        try:                                                     # (models sometimes explain) is ignored
            cand, _ = dec.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(cand, dict):
            obj = cand
            break
    if obj is None:
        return None
    labels = []
    for i in range(1, n + 1):
        v = obj.get(f"[{i}]", obj.get(str(i)))
        v = str(v).strip(' ."\'').lower() if v is not None else ""
        if v not in ("yes", "no"):
            return None
        labels.append(v == "yes")
    return labels


def claims_output(text, sents, aux):
    labels = parse_claim_labels(text, len(sents))
    aux.update(n_sentences=len(sents), reply=text[:500])
    if labels is None:
        aux["error"] = "unparsed reply"
        return {"score": None, "aux": aux}
    aux["labels"] = [int(x) for x in labels]
    return {"score": sum(labels) / len(labels), "aux": aux}


def json_span(text):
    """(start, end) character span of the first complete JSON object in text (the object parse_claim_labels reads)."""
    import json
    dec = json.JSONDecoder()
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        try:
            cand, end = dec.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(cand, dict):
            return start, end
    return None


class ClaimsJudgeLocal(Verifier):
    """Local HF model, greedy decoding with thinking disabled. aux["logodds"] keeps, per yes/no answer token, the
    log-sum-exp of yes-form minus no-form logits.

    score="share" (default): share of claims judged yes, the same score as the API judge.
    score="logodds" (2026-11-23, user decision; claims="whole" only): the yes-minus-no log-odds at the answer token
    inside the parsed JSON object, a continuous score with the same prompt as the API judge. Yes/no tokens in text
    outside the object (explanations) are ignored; aux["labels"] keeps the generated yes/no."""

    def __init__(self, repo, rev=None, batch_size=8, max_batch_tokens=65536, attn="flash_attention_2",
                 claims="split", score="share"):
        assert score in ("share", "logodds") and (score == "share" or claims == "whole"), (score, claims)
        self.repo, self.rev, self.claims, self.score_mode = repo, rev, claims, score
        self.batch_size, self.max_batch_tokens, self.attn = batch_size, max_batch_tokens, attn

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.path = model_dir(self.repo, self.rev)
        self.tok = AutoTokenizer.from_pretrained(self.path)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.path, dtype=torch.bfloat16, attn_implementation=self.attn).cuda().eval()
        forms = {i: self.tok.decode([i]).strip(' "\'').lower() for i in range(len(self.tok))}
        self.yes_ids = [i for i, f in forms.items() if f == "yes"]
        self.no_ids = [i for i, f in forms.items() if f == "no"]
        self.answer_ids = set(self.yes_ids + self.no_ids)

    def _ids(self, r, sents):
        text = self.tok.apply_chat_template([{"role": "user", "content": claims_prompt(r, sents)}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _generate(self, seqs, max_new):
        torch = self.torch
        n = max(map(len, seqs))
        pad = self.tok.pad_token_id
        ids = torch.tensor([[pad] * (n - len(s)) + s for s in seqs], device="cuda")
        mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs], device="cuda")
        with torch.no_grad():
            g = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new, do_sample=False,
                                    temperature=None, top_p=None, top_k=None, output_logits=True,
                                    return_dict_in_generate=True, pad_token_id=pad)
        new = g.sequences[:, n:].tolist()
        logits = torch.stack(g.logits, 1).float()  # batch x steps x vocab
        out = []
        for b, toks in enumerate(new):
            if self.tok.eos_token_id in toks:
                toks = toks[:toks.index(self.tok.eos_token_id)]
            lo = [float(logits[b, t, self.yes_ids].logsumexp(0) - logits[b, t, self.no_ids].logsumexp(0))
                  for t, k in enumerate(toks) if k in self.answer_ids]
            # character span of each answer token in the decoded reply (prefix decoding, same as the reply text)
            spans = [(len(self.tok.decode(toks[:t], skip_special_tokens=True)),
                      len(self.tok.decode(toks[:t + 1], skip_special_tokens=True)))
                     for t, k in enumerate(toks) if k in self.answer_ids]
            out.append((self.tok.decode(toks, skip_special_tokens=True), lo, len(toks), spans))
        return out

    def _answer_logodds(self, text, lo, spans):
        """Log-odds of the first yes/no answer token inside the first complete JSON object, else None."""
        span = json_span(text)
        if span is None:
            return None
        for (a, b), x in zip(spans, lo):
            if a >= span[0] and b <= span[1]:
                return x
        return None

    def score(self, items):
        sents = [judge_claims(r, self.claims) for r in items]
        seqs = [self._ids(r, s) for r, s in zip(items, sents)]
        out = [None] * len(items)
        order = sorted(range(len(items)), key=lambda i: len(seqs[i]))
        batches, cur = [], []
        for i in order:
            if cur and (len(cur) >= self.batch_size or (len(cur) + 1) * len(seqs[i]) > self.max_batch_tokens):
                batches.append(cur)
                cur = []
            cur.append(i)
        batches += [cur] if cur else []
        for batch in batches:
            max_new = max_answer_tokens(max(len(sents[i]) for i in batch))
            try:
                res = self._generate([seqs[i] for i in batch], max_new)
            except self.torch.cuda.OutOfMemoryError:
                self.torch.cuda.empty_cache()
                res = []
                for i in batch:  # retry one by one; still-failing items are reported, not scored
                    try:
                        res += self._generate([seqs[i]], max_answer_tokens(len(sents[i])))
                    except self.torch.cuda.OutOfMemoryError:
                        self.torch.cuda.empty_cache()
                        res.append(None)
            for i, rr in zip(batch, res):
                if rr is None:
                    out[i] = {"score": None, "aux": {"prompt_tokens": len(seqs[i]), "error": "cuda OOM at batch size 1"}}
                    continue
                text, lo, n_gen, spans = rr
                o = claims_output(text, sents[i], {"prompt_tokens": len(seqs[i]), "gen_tokens": n_gen,
                                                    "logodds": lo})
                if self.score_mode == "logodds" and o["score"] is not None:
                    x = self._answer_logodds(text, lo, spans)
                    o["aux"]["share"] = o["score"]
                    if x is None:
                        o["aux"]["error"] = "no answer token inside the JSON object"
                    o["score"] = x
                out[i] = o
        return out

    def modules(self):
        return {"llm": self.model.model}

    def loaded(self):
        return [self.model]

    def assets(self):
        return [self.path]

    def work_counts(self, outputs):
        return {"verification_units": sum(o["aux"].get("n_sentences", 0) for o in outputs)}


class ClaimsJudgeAPI(Verifier):
    """Claude API with the same prompt and parser; thinking disabled, default sampling (the model rejects others).
    The key comes from ANTHROPIC_API_KEY. Spend is priced per call and stops at max_usd for the run."""
    PRICES = {"claude-haiku-5-5": ((0.10, 0.50), (0.50, 2.50)),  # $/MTok (<=100K prompt, >100K prompt)
              "claude-sonnet-5-5": ((2.00, 10.00), (2.00, 10.00))}  # flat rate (skill model table, 2026-11-03)
    # Sonnet 5.5 rejects thinking={type: disabled} (400); between_tools is its thinking-off mode.
    THINKING_OFF = {"claude-sonnet-5-5": {"type": "between_tools"}}

    def __init__(self, model, max_workers=8, max_usd=10.0, claims="split"):
        self.model, self.max_workers, self.max_usd, self.claims = model, max_workers, max_usd, claims

    def load(self):
        import threading
        import anthropic
        assert self.model in self.PRICES, f"no price recorded for {self.model}"
        self.anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=8)
        self.lock, self.spent = threading.Lock(), 0.0

    def _call(self, r, sents):
        aux = {}
        with self.lock:
            if self.spent >= self.max_usd:
                aux["error"] = f"budget cap ${self.max_usd} reached"
                return {"score": None, "aux": aux}
        try:
            resp = self.client.messages.create(
                model=self.model, max_tokens=max_answer_tokens(len(sents)),
                thinking=self.THINKING_OFF.get(self.model, {"type": "disabled"}),
                messages=[{"role": "user", "content": claims_prompt(r, sents)}])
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
        return claims_output(text, sents, aux)

    def score(self, items):
        from concurrent.futures import ThreadPoolExecutor
        sents = [judge_claims(r, self.claims) for r in items]
        with ThreadPoolExecutor(self.max_workers) as pool:
            return list(pool.map(self._call, items, sents))

    def work_counts(self, outputs):
        return {"verification_units": sum(o["aux"].get("n_sentences", 0) for o in outputs)}
