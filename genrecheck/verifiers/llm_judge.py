"""LLM judges run locally with Hugging Face Transformers, and the prompts shared by all LLM judges.

Main prompt: the LLM-AggreFact prompt of MiniCheck (Tang, Laban & Durrett, EMNLP 2024, Table 28), with the target as
the only claim. The local judges read their score from the answer token; the API judge asks for a probability
(claude_judge.py). A reply that cannot be parsed is a failure and gets no score.
"""
import json

from genrecheck.common import model_dir
from genrecheck.verifiers.base import Verifier

MAIN_PROMPT = (
    "Determine whether each of the provided claims are consistent with the corresponding document. Consistency in "
    "this context implies that all information presented in a claim is substantiated by the document. If not, it "
    "should be considered inconsistent.\n"
    "Document: {document}\n"
    "Claims: {claims}\n"
    "Claims are displayed with sentence indices. Please evaluate each claim's consistency with the document by "
    'responding with either "yes" or "no" in the JSON format: {{"[1]": ..., "[2]": ..., ...}}.\n'
    "Answer:")
DIRECT_PROMPT = (
    "Decide whether the summary is faithful to the source: every piece of information in the summary "
    "must be supported by the source. Information that is contradicted by the source or cannot be "
    "verified from it makes the summary unfaithful.\n\n"
    "Source:\n{source}\n\nSummary:\n{summary}\n\n"
    "Is the summary fully supported by the source? Answer with Yes or No.")
MAX_ANSWER_TOKENS = 2112  # models sometimes explain before the JSON object


def main_prompt(r):
    return MAIN_PROMPT.format(document=r["source"], claims=f"[1] {r['summary']}")


def first_json(text):
    """(object, start, end) of the first complete JSON object in the reply, or None. Other text is ignored."""
    dec = json.JSONDecoder()
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        try:
            obj, end = dec.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj, start, end
    return None


def parse_label(text):
    """True for yes, False for no, None when the reply has no valid label."""
    found = first_json(text)
    if found is None:
        return None
    v = found[0].get("[1]", found[0].get("1"))
    v = str(v).strip(' ."\'').lower() if v is not None else ""
    return {"yes": True, "no": False}.get(v)


class LocalJudge(Verifier):
    """Local LLM with the main prompt: greedy decoding, thinking disabled. Score = log-odds of yes against no at the
    answer token inside the JSON reply (log-sum-exp over all yes and no token forms). Yes/no tokens in text outside
    the JSON object are ignored."""

    def __init__(self, repo, rev=None, batch_size=8, max_batch_tokens=65536, attn="flash_attention_2"):
        self.repo, self.rev = repo, rev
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

    def _ids(self, r):
        text = self.tok.apply_chat_template([{"role": "user", "content": main_prompt(r)}], tokenize=False,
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
        _, start, end = first_json(text)
        for (a, b), x in zip(spans, lo):
            if a >= start and b <= end:
                return x
        return None

    def score(self, items):
        seqs = [self._ids(r) for r in items]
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
                res = self._generate([seqs[i] for i in batch], MAX_ANSWER_TOKENS)
            except self.torch.cuda.OutOfMemoryError:
                self.torch.cuda.empty_cache()
                res = []
                for i in batch:  # retry one by one; still-failing items are reported, not scored
                    try:
                        res += self._generate([seqs[i]], MAX_ANSWER_TOKENS)
                    except self.torch.cuda.OutOfMemoryError:
                        self.torch.cuda.empty_cache()
                        res.append(None)
            for i, rr in zip(batch, res):
                if rr is None:
                    out[i] = {"score": None, "aux": {"prompt_tokens": len(seqs[i]), "error": "cuda OOM at batch size 1"}}
                    continue
                text, lo, n_gen, spans = rr
                aux = {"prompt_tokens": len(seqs[i]), "gen_tokens": n_gen, "logodds": lo, "reply": text[:500]}
                label = parse_label(text)
                x = None if label is None else self._answer_logodds(text, lo, spans)
                if label is None:
                    aux["error"] = "unparsed reply"
                else:
                    aux["label"] = int(label)
                    if x is None:
                        aux["error"] = "no answer token inside the JSON object"
                out[i] = {"score": x, "aux": aux}
        return out

    def modules(self):
        return {"llm": self.model.model}

    def loaded(self):
        return [self.model]

    def assets(self):
        return [self.path]

    def work_counts(self, outputs):
        return {"verification_units": len(outputs)}


class DirectJudge(Verifier):
    """Second prompt of the robustness check. One forward pass, no generation:
    score = log P(Yes) - log P(No) at the answer position."""

    def __init__(self, repo, rev=None, batch_size=8, max_batch_tokens=65536, attn="flash_attention_2"):
        self.repo, self.rev = repo, rev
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
        text = DIRECT_PROMPT.format(source=r["source"], summary=r["summary"])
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
