"""Reasoning verifiers that write a rationale before their label (both ACL Findings 2026), run with HF generate
(PyTorch only, no vLLM) and the official prompts and sampling settings.

HalluGuard-Qwen3-4B: model-card prompt and decoding (thinking on, T=0.6, top-p 0.95, top-k 20), one
(document, claim) prompt per item. Native label: <classification> GROUNDED = supported.
The card allows 32768 new tokens; we cap at max_new_tokens=8192 (reported; capped outputs are counted).

FaithLens: official LLMCheck logic (github.com/S1s-Z/FaithLens, which runs it on vLLM): claim split into NLTK
sentences, document into chunks of max_model_len-300 tokens, one prompt per chunk x sentence, T=0.6, top-p 1,
up to 8192 new tokens. Native support of a prompt = 1 if its lower-cased text contains "<answer>yes</answer>"
or "<answer> yes </answer>" (the official check) else 0; item = min over sentences of max over chunks,
label = score > 0.5.

Continuous score (our adapter, reported as such): during generation the raw next-token logits of the label
variants are recorded before temperature / top-k / top-p, and at the step where the label word was written
the score is logsumexp(positive variants) - logsumexp(negative variants); FaithLens aggregates it like its
native score. The variants are the decision tokens in context: BPE merges the tag's closing ">" with the
label (Qwen3 writes ">G" / ">H" after "<classification", Llama-3 writes ">No" but ">", "yes"), so each
label word is encoded after each tag variant and the first token that differs from the tag alone is taken. Native outputs and the full generated text are kept in aux. A FaithLens prompt without a
parsable answer follows the official rule (support 0) and gets the floor log-odds NO_ANSWER; a HalluGuard item
without a classification fails, since its card gives no rule.
"""
import hashlib
import importlib.util
import json
import re

from svb.common import code_dir, model_dir
from svb.methods.base import Verifier

NO_ANSWER = -1000.0


class _Recorder:
    """Logits processor that keeps the raw logits of the candidate label tokens at every step."""

    def __init__(self, ids):
        self.ids, self.steps, self.norm = ids, [], []

    def __call__(self, input_ids, scores):
        x = scores.float()
        self.steps.append(x[:, self.ids])
        self.norm.append(x.logsumexp(-1))
        return scores


class _ReasoningJudge(Verifier):
    repo = POS = NEG = TAGS = PATTERN = None
    sampling = {}

    def __init__(self, batch_size=16, max_batch_tokens=131072, max_new_tokens=8192, attn="flash_attention_2"):
        self.batch_size, self.max_batch_tokens = batch_size, max_batch_tokens
        self.max_new_tokens, self.attn = max_new_tokens, attn

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.path = model_dir(self.repo)
        self.tok = AutoTokenizer.from_pretrained(self.path)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.path, dtype=torch.bfloat16, attn_implementation=self.attn).cuda().eval()
        self.pos_ids, self.neg_ids = self.decision_ids(self.POS), self.decision_ids(self.NEG)
        assert not set(self.pos_ids) & set(self.neg_ids), (self.pos_ids, self.neg_ids)
        self.cand = torch.tensor(self.pos_ids + self.neg_ids, device="cuda")
        self.eos = self.stop_ids()

    def stop_ids(self):
        return [self.tok.eos_token_id]

    def decision_ids(self, words):
        ids = set()
        for tag in self.TAGS:
            base = self.tok.encode(tag, add_special_tokens=False)
            for w in words:
                full = self.tok.encode(tag + w, add_special_tokens=False)
                i = next((j for j, (a, b) in enumerate(zip(base, full)) if a != b), len(base))
                ids.add(full[i])
        return sorted(ids)

    # --- generation -------------------------------------------------------------------------------------
    def _generate(self, seqs, seed):
        torch = self.torch
        from transformers import LogitsProcessorList
        n, pad = max(map(len, seqs)), self.tok.pad_token_id
        ids = torch.tensor([[pad] * (n - len(s)) + s for s in seqs], device="cuda")
        mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs], device="cuda")
        rec = _Recorder(self.cand)
        torch.manual_seed(seed)
        with torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=mask, do_sample=True,
                                      max_new_tokens=self.max_new_tokens, pad_token_id=pad,
                                      eos_token_id=self.eos, logits_processor=LogitsProcessorList([rec]),
                                      **self.sampling)
        gen = out[:, n:].tolist()
        steps, norm = torch.stack(rec.steps, 1).cpu(), torch.stack(rec.norm, 1).cpu()
        res = []
        for b, g in enumerate(gen):
            stop = next((i for i, t in enumerate(g) if t in self.eos), None)
            capped = stop is None
            g = g if capped else g[:stop]
            res.append(dict(gen=g, steps=steps[b, :len(g)], norm=norm[b, :len(g)], capped=capped))
        return res

    def _run(self, seqs, seed):
        """Generate in place-order; on CUDA OOM halve the batch, a single prompt that still fails is None."""
        try:
            return self._generate(seqs, seed)
        except self.torch.cuda.OutOfMemoryError:
            self.torch.cuda.empty_cache()
            if len(seqs) == 1:
                return [None]
            h = len(seqs) // 2
            return self._run(seqs[:h], seed) + self._run(seqs[h:], seed + 1)

    def generate_all(self, prompts, keys):
        """prompts: chat-formatted strings; keys: ids used to seed each batch. Returns one result per prompt."""
        seqs = [self.tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        out, cur = [None] * len(seqs), []

        def flush():
            seed = int(hashlib.sha1(keys[cur[0]].encode()).hexdigest()[:8], 16)
            for i, r in zip(cur, self._run([seqs[i] for i in cur], seed)):
                out[i] = r if r is None else dict(r, prompt_tokens=len(seqs[i]))
            cur.clear()

        for i in order:
            room = self.max_batch_tokens // (len(seqs[i]) + 1024)
            if cur and len(cur) >= max(1, min(self.batch_size, room)):
                flush()
            cur.append(i)
        if cur:
            flush()
        return out

    # --- label reading ----------------------------------------------------------------------------------
    def read_label(self, r):
        """Last label match in the generated text -> (label word, log-odds, label mass, token-in-set)."""
        text = self.tok.decode(r["gen"], skip_special_tokens=False)
        m = None
        for m in re.finditer(self.PATTERN, text, flags=re.IGNORECASE):
            pass
        if m is None:
            return text, None
        c, g, lo, hi = m.start(1), r["gen"], 0, len(r["gen"]) - 1
        while lo < hi:  # first generated token whose decoded prefix reaches the label word
            mid = (lo + hi) // 2
            if len(self.tok.decode(g[:mid + 1], skip_special_tokens=False)) > c:
                hi = mid
            else:
                lo = mid + 1
        x, k = r["steps"][lo], len(self.pos_ids)
        lab = dict(word=m.group(1), log_odds=float(x[:k].logsumexp(0) - x[k:].logsumexp(0)),
                   label_mass=float((x.logsumexp(0) - r["norm"][lo]).exp()),
                   token_in_set=g[lo] in self.pos_ids + self.neg_ids)
        return text, lab

    def modules(self):
        return {"llm": self.model.model}

    def loaded(self):
        return [self.model]

    def assets(self):
        return [self.path]


class HalluGuard(_ReasoningJudge):
    repo = "lrsbrgrn/HalluGuard-Qwen3-4B"
    POS, NEG = ["GROUNDED"], ["HALLUCINATED_INTRINSIC", "HALLUCINATED_EXTRINSIC"]
    TAGS = ["<classification>", "<classification> ", "<classification>\n"]
    PATTERN = r"<classification>\s*(GROUNDED|HALLUCINATED_INTRINSIC|HALLUCINATED_EXTRINSIC)"
    sampling = dict(temperature=0.6, top_p=0.95, top_k=20)

    def stop_ids(self):
        return sorted({self.tok.eos_token_id, *self.tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])})

    @staticmethod
    def create_prompt(document, claim):  # verbatim from the model card
        return json.dumps({
            "instructions": [
                "You will be given a document and a claim.",
                "Decide whether the claim is 'GROUNDED', 'HALLUCINATED_INTRINSIC', or 'HALLUCINATED_EXTRINSIC' based ONLY on the document.",
                "Definitions:",
                "  - GROUNDED: The claim is fully supported by the document. All relevant parts are directly verifiable from the document.",
                "  - HALLUCINATED_INTRINSIC: The claim contradicts what the document states or clearly implies.",
                "  - HALLUCINATED_EXTRINSIC: The claim includes information that is not stated or implied in the document and cannot be verified using only the document (it requires external knowledge).",
                "Justification requirements:",
                "  - Your justification MUST be evidence-grounded.",
                "  - Explicitly refer to the relevant parts of the document (by quoting or paraphrasing them).",
                "  - Explain how these parts SUPPORT, CONTRADICT, or FAIL TO SUPPORT the claim.",
                "  - Do NOT use any external knowledge; rely only on the provided document.",
                "Answer format (VERY IMPORTANT):",
                "  - You MUST respond using EXACTLY the following XML structure:",
                "    <answer>",
                "      <classification>CATEGORY</classification>",
                "      <justification>Your reasoning here</justification>",
                "    </answer>",
                "  - CATEGORY must be ONE of: GROUNDED, HALLUCINATED_INTRINSIC, HALLUCINATED_EXTRINSIC.",
                "  - The <justification> must briefly explain your reasoning and cite evidence from the document.",
                "  - Do NOT add any other text before or after the <answer>...</answer> block.",
                "  - Do NOT add any extra tags or attributes.",
            ],
            "document": f"'{document}'",
            "claim": f"'{claim}'",
        })

    def score(self, items):
        prompts = [self.tok.apply_chat_template([{"role": "user", "content": self.create_prompt(r["source"], r["summary"])}],
                                                tokenize=False, add_generation_prompt=True, enable_thinking=True)
                   for r in items]
        out = []
        for r, g in zip(items, self.generate_all(prompts, [r["id"] for r in items])):
            if g is None:
                out.append({"score": None, "aux": {"error": "cuda OOM at batch size 1"}})
                continue
            text, lab = self.read_label(g)
            aux = {"prompt_tokens": g["prompt_tokens"], "gen_tokens": len(g["gen"]), "capped": g["capped"],
                   "text": text}
            if lab is None:
                out.append({"score": None, "aux": dict(aux, error="no classification in output")})
                continue
            aux.update(native_class=lab["word"].upper(), native_label=int(lab["word"].upper() == "GROUNDED"),
                       label_mass=lab["label_mass"], token_in_set=lab["token_in_set"])
            out.append({"score": lab["log_odds"], "aux": aux})
        return out

    def work_counts(self, outputs):
        return {"verification_units": len(outputs)}


FAITHLENS_CODE = code_dir("S1s-Z__FaithLens")


class FaithLens(_ReasoningJudge):
    repo = "ssz1111/FaithLens"
    POS, NEG = ["yes", "Yes", "YES"], ["no", "No", "NO"]
    TAGS = ["<answer>", "<answer> ", "<answer>\n"]
    PATTERN = r"<answer>\s*(yes|no)\b"
    sampling = dict(temperature=0.6, top_p=1.0, top_k=0)

    def __init__(self, max_model_len=32768, **kw):
        super().__init__(**kw)
        self.chunk_size = max_model_len - 300  # official default_chunk_size

    def load(self):
        super().load()
        spec = importlib.util.spec_from_file_location("faithlens_prompts", f"{FAITHLENS_CODE}/faithlens/prompts.py")
        prompts = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prompts)
        self.user_prompt = prompts.USER_PROMPT_OURS

    def stop_ids(self):  # official stop_token_ids: tokenizer eos and <|eot_id|>
        return sorted({self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|eot_id|>")})

    def _doc_chunks(self, doc):
        """Official LLMCheck.get_all_chunks_per_doc."""
        import nltk
        sents = []
        for block in doc.split("\n"):
            sents += nltk.sent_tokenize(block) + ["\n"]
        sents = sents[:-1] or [""]
        chunks, cur, size = [], [], 0
        for s in sents:
            k = len(self.tok(s, add_special_tokens=False)["input_ids"])
            if size + k > self.chunk_size:
                chunks.append(" ".join(cur))
                cur, size = [s], k
            else:
                cur.append(s)
                size += k
        if cur:
            chunks.append(" ".join(cur))
        chunks = [c.replace(" \n ", "\n").strip() for c in chunks]
        return [c for c in chunks if c] or [""]

    def score(self, items):
        import nltk
        prompts, keys, owner = [], [], []
        shape = []
        for k, r in enumerate(items):
            chunks, sents = self._doc_chunks(r["source"]), nltk.sent_tokenize(r["summary"]) or [r["summary"]]
            shape.append((len(chunks), len(sents)))
            for c in chunks:
                for s in sents:
                    user = self.user_prompt.replace("[DOCUMENT]", c).replace("[CLAIM]", s)
                    prompts.append(self.tok.apply_chat_template([{"role": "user", "content": user}],
                                                                tokenize=False, add_generation_prompt=True))
                    keys.append(r["id"])
                    owner.append(k)
        gens = self.generate_all(prompts, keys)
        units = [[] for _ in items]
        for k, g in zip(owner, gens):
            units[k].append(g)
        out = []
        for (n_chunks, n_sents), us in zip(shape, units):
            if any(g is None for g in us):
                out.append({"score": None, "aux": {"error": "cuda OOM at batch size 1"}})
                continue
            native, cont, texts, unparsed, masses, in_set = [], [], [], 0, [], 0
            for g in us:
                text, lab = self.read_label(g)
                low = text.lower()
                native.append(1.0 if ("<answer> yes </answer>" in low or "<answer>yes</answer>" in low) else 0.0)
                if lab is None:
                    unparsed += 1
                else:
                    masses.append(lab["label_mass"])
                    in_set += lab["token_in_set"]
                cont.append(NO_ANSWER if lab is None else lab["log_odds"])
                texts.append(text)
            # prompts are chunk-major (chunk 0: all sentences, chunk 1: ...): max over chunks, min over sentences
            per_sent = lambda v: [max(v[c * n_sents + s] for c in range(n_chunks)) for s in range(n_sents)]
            native_score = min(per_sent(native))
            out.append({"score": min(per_sent(cont)),
                        "aux": {"native_score": native_score, "native_label": int(native_score > 0.5),
                                "n_chunks": n_chunks, "n_sentences": n_sents, "unparsed": unparsed,
                                "min_label_mass": min(masses, default=None), "token_in_set": in_set,
                                "prompt_tokens": sum(g["prompt_tokens"] for g in us),
                                "gen_tokens": sum(len(g["gen"]) for g in us),
                                "capped": sum(g["capped"] for g in us), "texts": texts}})
        return out

    def code_paths(self):
        return [FAITHLENS_CODE]

    def work_counts(self, outputs):
        ok = [o for o in outputs if o["score"] is not None]
        return {"source_chunks": sum(o["aux"]["n_chunks"] for o in ok),
                "verification_units": sum(o["aux"]["n_chunks"] * o["aux"]["n_sentences"] for o in ok)}
