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
        query = f"Query:\n{r['query']}\n\n" if r.get("query") else ""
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
