"""MiniCheck family with the official code (github.com/Liyan06/MiniCheck) and local weights.

Encoders (RoBERTa / DeBERTa / Flan-T5): the official Inferencer does the chunking and scoring; only its
__init__ is replaced, because it hard-codes hub ids. Official granularity checks the whole summary as one
claim; granularity="sentence" follows the authors' suggestion to split the claim and is aggregated with min.

Bespoke-MiniCheck-7B: the official LLMCheck runs on vLLM; BespokePT re-implements the same logic in PyTorch
(chunks of max_model_len-300 tokens, one prompt per chunk x claim sentence, P(yes) from the top-5 next-token
probabilities, max over chunks then min over sentences).
"""
import sys

from svb.common import code_dir, model_dir
from svb.methods.base import Verifier, seq2seq_modules, use_code

CODE = code_dir("Liyan06__MiniCheck")
REPOS = {"roberta-large": "lytang/MiniCheck-RoBERTa-Large",
         "deberta-v3-large": "lytang/MiniCheck-DeBERTa-v3-Large",
         "flan-t5-large": "lytang/MiniCheck-Flan-T5-Large"}


def sentences(text):
    import nltk
    return nltk.sent_tokenize(text) or [text]


def chunk_sentences(sents, n, count):
    """Official greedy chunker: append sentences while the running count stays <= n."""
    cur, size = [], 0
    for s in sents:
        k = count(s)
        if size + k > n:
            yield " ".join(cur)
            cur, size = [s], k
        else:
            cur.append(s)
            size += k
    if cur:
        yield " ".join(cur)


def fix_rotary_buffers(model):
    """transformers 5 builds remote-code models on the meta device; the non-persistent RoPE buffer `inv_freq`
    of InternLM2 is not in the checkpoint and is left as uninitialized memory. Recompute it as the remote
    __init__ does: 1 / base^(arange(0, dim, 2) / dim)."""
    import torch
    n = 0
    for m in model.modules():
        if hasattr(m, "inv_freq") and hasattr(m, "base") and hasattr(m, "dim"):
            m.inv_freq.copy_(1.0 / (m.base ** (torch.arange(0, m.dim, 2, dtype=torch.float32,
                                                            device=m.inv_freq.device) / m.dim)))
            n += 1
    assert n > 0, "no rotary embedding found"


class MiniCheckEncoder(Verifier):
    def __init__(self, variant, granularity="summary", batch_size=16):
        assert granularity in ("summary", "sentence")
        self.variant, self.granularity, self.batch_size = variant, granularity, batch_size

    def load(self):
        import torch.nn as nn
        from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer
        use_code(CODE)
        from minicheck.inference import Inferencer, sent_tokenize_with_newlines
        self.split_doc = sent_tokenize_with_newlines
        self.path = model_dir(REPOS[self.variant])
        inf = Inferencer.__new__(Inferencer)  # official methods, local weights (mirrors Inferencer.__init__)
        inf.model_name = self.variant
        if self.variant == "flan-t5-large":
            inf.model = AutoModelForSeq2SeqLM.from_pretrained(self.path, device_map="auto")
            inf.tokenizer = AutoTokenizer.from_pretrained(self.path)
            inf.max_model_len, inf.max_output_length = 2048, 256
        else:
            inf.max_model_len = 512 if self.variant == "roberta-large" else 2048
            config = AutoConfig.from_pretrained(self.path, num_labels=2, finetuning_task="text-classification")
            config.problem_type = "single_label_classification"
            inf.tokenizer = AutoTokenizer.from_pretrained(self.path, use_fast=True)
            inf.model = AutoModelForSequenceClassification.from_pretrained(self.path, config=config, device_map="auto")
        inf.model.eval()
        inf.batch_size = self.batch_size
        inf.softmax = nn.Softmax(dim=-1)
        inf.chunk_size = 500 if self.variant == "flan-t5-large" else 400  # official defaults
        self.inf = inf

    def score(self, items):
        out = []
        for r in items:
            claims = [r["summary"]] if self.granularity == "summary" else sentences(r["summary"])
            per_claim = [self.inf.inference_per_example(r["source"], c) for c in claims]
            out.append({"score": min(o["max_support_prob"] for o in per_claim),
                        "aux": {"n_claims": len(claims), "n_chunks": len(per_claim[0]["used_chunks"])}})
        return out

    def _chunks(self, doc):
        if self.variant == "flan-t5-large":
            count = lambda s: len(s.split())
        else:
            count = lambda s: len(self.inf.tokenizer(s, add_special_tokens=False, max_length=self.inf.max_model_len,
                                                     truncation=True)["input_ids"])
        sents = self.split_doc(doc) or [""]
        chunks = [c.replace(" \n ", "\n").strip() for c in chunk_sentences(sents, self.inf.chunk_size, count)]
        return [c for c in chunks if c]

    def coverage(self, r):
        """Fraction of each claim's tokens that survive the max_model_len cut (source is fully chunked)."""
        tok, eos = self.inf.tokenizer, self.inf.tokenizer.eos_token
        n = lambda t: len(tok(t)["input_ids"])
        claims = [r["summary"]] if self.granularity == "summary" else sentences(r["summary"])
        kept = 1.0
        for ch in self._chunks(r["source"]):
            room = self.inf.max_model_len - n(ch + eos)
            for c in claims:
                kept = min(kept, max(0.0, min(1.0, room / max(1, len(tok(c, add_special_tokens=False)["input_ids"])))))
        return {"source_read_frac": 1.0, "claim_kept_frac": kept}

    def modules(self):
        if self.variant == "flan-t5-large":
            return seq2seq_modules("minicheck", self.inf.model)
        return {"minicheck": self.inf.model}

    def loaded(self):
        return [self.inf.model]

    def assets(self):
        return [self.path]

    def code_paths(self):
        return [CODE]

    def work_counts(self, outputs):
        return {"source_chunks": sum(o["aux"]["n_chunks"] for o in outputs),
                "verification_units": sum(o["aux"]["n_claims"] * o["aux"]["n_chunks"] for o in outputs)}


class BespokePT(Verifier):
    def __init__(self, batch_size=8, max_batch_tokens=65536, max_model_len=32768, attn="flash_attention_2"):
        self.batch_size, self.max_batch_tokens, self.attn = batch_size, max_batch_tokens, attn
        self.chunk_size = max_model_len - 300  # official default chunk size

    def load(self):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        use_code(CODE)
        from minicheck.inference import sent_tokenize_with_newlines
        from minicheck.utils import SYSTEM_PROMPT, USER_PROMPT
        self.torch, self.split_doc = torch, sent_tokenize_with_newlines
        self.system, self.user = SYSTEM_PROMPT, USER_PROMPT
        self.path = model_dir("bespokelabs/Bespoke-MiniCheck-7B")
        self.tok = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        # The InternLM2 remote code picks its attention class from config.attn_implementation ("eager" in the
        # published config); the loader argument is ignored by it (and rejected by transformers' FA2 check),
        # so only the config field is set.
        config = AutoConfig.from_pretrained(self.path, trust_remote_code=True)
        config.attn_implementation = self.attn
        self.model = AutoModelForCausalLM.from_pretrained(self.path, config=config, trust_remote_code=True,
                                                          dtype=torch.bfloat16).cuda().eval()
        assert type(self.model.model.layers[0].attention).__name__.lower().find(self.attn.split("_")[0]) >= 0
        fix_rotary_buffers(self.model)
        remote = sys.modules[type(self.model.model).__module__]
        if hasattr(remote, "unpad_input"):  # flash-attn >= 2.7 returns a 5th value the remote code does not unpack
            unpad = remote.unpad_input
            remote.unpad_input = lambda *a, **k: unpad(*a, **k)[:4]
        # fp32 output layer so next-token probabilities are not quantized by bf16 logits (see llm_judge.py)
        self.out_w = self.model.get_output_embeddings().weight.float()
        self.yes_ids = {i for i in range(len(self.tok)) if self.tok.decode([i]).lower() == "yes"}

    def _chunks(self, doc):
        count = lambda s: len(self.tok(s, add_special_tokens=False)["input_ids"])
        sents = self.split_doc(doc) or [""]
        chunks = [c.replace(" \n ", "\n").strip() for c in chunk_sentences(sents, self.chunk_size, count)]
        return [c for c in chunks if c] or [""]

    def _prompt(self, chunk, claim):
        msgs = [{"role": "system", "content": self.system},
                {"role": "user", "content": self.user.replace("[DOCUMENT]", chunk).replace("[CLAIM]", claim)}]
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return self.tok(text)["input_ids"]  # vLLM tokenizes string prompts with special tokens

    def _forward(self, seqs):
        torch = self.torch
        n = max(map(len, seqs))
        pad = self.tok.pad_token_id
        ids = torch.tensor([[pad] * (n - len(s)) + s for s in seqs], device="cuda")
        mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs], device="cuda")
        with torch.no_grad():
            # use_cache=False: the remote cache path calls DynamicCache.from_legacy_cache (gone in transformers 5)
            h = self.model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[:, -1, :]
            probs = (h.float() @ self.out_w.T).double().softmax(-1)  # float64: fewer ties near P = 0 or 1
            top_p, top_i = probs.topk(5, dim=-1)  # official: logprobs=5, sum P over tokens decoding to "yes"
        return [sum(p for p, i in zip(ps, is_) if i in self.yes_ids) for ps, is_ in zip(top_p.tolist(), top_i.tolist())]

    def score(self, items):
        jobs = []  # (item index, chunk index, sentence index, token ids)
        shapes = []
        for k, r in enumerate(items):
            chunks, sents = self._chunks(r["source"]), sentences(r["summary"])
            shapes.append((len(chunks), len(sents)))
            jobs += [(k, a, b, self._prompt(c, s)) for a, c in enumerate(chunks) for b, s in enumerate(sents)]
        probs = {}
        order = sorted(range(len(jobs)), key=lambda j: len(jobs[j][3]))
        batch = []
        for j in order + [None]:
            if batch and (j is None or len(batch) >= self.batch_size
                          or (len(batch) + 1) * len(jobs[j][3]) > self.max_batch_tokens):
                for jj, p in zip(batch, self._forward([jobs[x][3] for x in batch])):
                    probs[jj] = p
                batch = []
            if j is not None:
                batch.append(j)
        mats = [[[0.0] * ns for _ in range(nc)] for nc, ns in shapes]
        for j, (k, a, b, _) in enumerate(jobs):
            mats[k][a][b] = probs[j]
        return [{"score": min(max(col) for col in zip(*m)), "aux": {"n_chunks": nc, "n_claims": ns}}
                for m, (nc, ns) in zip(mats, shapes)]

    def modules(self):
        return {"bespoke": self.model.model}

    def loaded(self):
        return [self.model]

    def assets(self):
        return [self.path]

    def code_paths(self):
        return [CODE]

    def work_counts(self, outputs):
        return {"source_chunks": sum(o["aux"]["n_chunks"] for o in outputs),
                "verification_units": sum(o["aux"]["n_claims"] * o["aux"]["n_chunks"] for o in outputs)}
