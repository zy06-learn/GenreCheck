"""ECSP sentence decontextualisation (Deng, Chen & Vlachos, EMNLP 2025 main; github.com/Tswings/ECSP @3f8c5e8)
with the official prompts (EDU_prompts.py) and the official parsing, run as batched HF generation.

Official steps (EDU_for_decontextualisation.py), one sample = (target sentence, context paragraph):
 1 segment every sentence of the context (nltk sent_tokenize) into EDUs; the target's EDUs are those of the
   first context sentence that contains it or is contained in it;
 2 identify the target's ambiguous EDUs;
 3 for each ambiguous EDU select relevant EDUs from the context, drop those of the target itself, and always
   add the context's first EDU when it is not there yet;
 4 rewrite once per ambiguous EDU, in order, each round starting from the previous rewrite; the result is the
   last parsed "Explicated Sentence:" line, else the original sentence.
Greedy decoding, at most 512 new tokens (paper section 3.3; official prompt_for_llama).

Batching only regroups the official calls: step 1 is pooled over the unique context sentences, steps 2-3 over
all targets, step 4 runs round by round. Every raw LLM output is kept.
"""
import copy
import importlib.util
import re

from nltk.tokenize import sent_tokenize

from svb.common import code_dir

ECSP_CODE = code_dir("Tswings__ECSP")
EDU_LINE = re.compile(r"EDU \d+:")


def official_prompts():
    spec = importlib.util.spec_from_file_location("ecsp_prompts", f"{ECSP_CODE}/EDU_prompts.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def parse_edus(text):
    """Official parser: lines that start with 'EDU <n>:'; the text after 'EDU <n>: '."""
    out = []
    for line in text.split("\n"):
        if EDU_LINE.match(line):
            found = re.findall(r"EDU \d+: (.*)", line)
            out.append(found[0] if found else "")
    return out


def parse_explicated(text):
    """Official step-4 parser: the last line starting with 'Explicated Sentence:' (None if there is none)."""
    found = None
    for line in text.split("\n"):
        if re.match(r"Explicated Sentence:", line):
            m = re.findall(r"Explicated Sentence: (.*)", line)
            found = m[0] if m else ""
    return found


def numbered(edus):
    return "".join(f"EDU {i + 1}: {e}\n" for i, e in enumerate(edus))


class HFChat:
    """Greedy batched chat generation. For decoder-only models whose every layer is softmax attention, a token
    prefix shared by all prompts of a step (the official instructions and demonstrations) is prefilled once and
    its KV cache reused; hybrid linear-attention models (Qwen3.5) are prefilled in full, since a padded gap
    between prefix and suffix would change their recurrent state."""

    def __init__(self, path, max_new_tokens=512, batch_size=32, max_batch_tokens=262144, prefix_cache=True,
                 attn="flash_attention_2", chat_kwargs=None, quant=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        kw = {}
        if quant == "fp8":  # weights quantised at load time (128x128 blocks, dynamic activations); bf16 70B does not fit GB10
            from transformers import FineGrainedFP8Config
            kw = dict(quantization_config=FineGrainedFP8Config(), device_map="cuda")
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation=attn, **kw)
        self.model = (self.model if quant else self.model.cuda()).eval()
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        stop = {self.tok.eos_token_id}
        for t in ("<|eot_id|>", "<|im_end|>"):
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i != self.tok.unk_token_id:
                stop.add(i)
        self.eos = sorted(stop)
        cfg = getattr(self.model.config, "text_config", self.model.config)
        self.prefix_cache = prefix_cache and set(getattr(cfg, "layer_types", None) or ["full_attention"]) <= {"full_attention"}
        self.max_new_tokens, self.batch_size, self.max_batch_tokens = max_new_tokens, batch_size, max_batch_tokens
        self.chat_kwargs = chat_kwargs or {}
        self.stats = dict(calls=0, prompt_tokens=0, prefilled_tokens=0, generated_tokens=0)

    def encode(self, prompt):
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, **self.chat_kwargs)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _prefix(self, seqs):
        if not self.prefix_cache or len(seqs) < 2:
            return []
        first, n = seqs[0], min(map(len, seqs)) - 1  # keep >= 1 suffix token per prompt
        for s in seqs[1:]:
            n = min(n, next((i for i, (a, b) in enumerate(zip(first, s)) if a != b), n))
        return first[:n] if n >= 128 else []

    def _batch(self, seqs, prefix, cache):
        torch = self.torch
        p = len(prefix)
        suf = [s[p:] for s in seqs]
        n = max(map(len, suf))
        ids = torch.tensor([prefix + [self.pad] * (n - len(s)) + s for s in suf], device="cuda")
        mask = torch.tensor([[1] * p + [0] * (n - len(s)) + [1] * len(s) for s in suf], device="cuda")
        kw = {}
        if cache is not None:
            c = copy.deepcopy(cache)
            c.batch_repeat_interleave(len(seqs))
            kw["past_key_values"] = c
        with torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=mask, do_sample=False, temperature=None,
                                      top_p=None, top_k=None, max_new_tokens=self.max_new_tokens,
                                      eos_token_id=self.eos, pad_token_id=self.pad, **kw)
        res = []
        for g in out[:, p + n:].tolist():
            stop = next((i for i, t in enumerate(g) if t in self.eos), len(g))
            res.append(g[:stop])
        self.stats["prefilled_tokens"] += sum(len(s) for s in suf)
        return res

    def generate(self, prompts):
        torch = self.torch
        seqs = [self.encode(p) for p in prompts]
        prefix = self._prefix(seqs)
        cache = None
        if prefix:
            with torch.no_grad():
                cache = self.model(input_ids=torch.tensor([prefix], device="cuda"), use_cache=True).past_key_values
            self.stats["prefilled_tokens"] += len(prefix)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        out, cur = [None] * len(seqs), []

        def flush():
            try:
                gens = self._batch([seqs[i] for i in cur], prefix, cache)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                gens = [self._batch([seqs[i]], prefix, cache)[0] for i in cur]
            for i, g in zip(cur, gens):
                out[i] = self.tok.decode(g, skip_special_tokens=True)
                self.stats["generated_tokens"] += len(g)
            cur.clear()

        for i in order:
            room = self.max_batch_tokens // (len(seqs[i]) + self.max_new_tokens)
            if cur and len(cur) >= max(1, min(self.batch_size, room)):
                flush()
            cur.append(i)
        if cur:
            flush()
        self.stats["calls"] += len(seqs)
        self.stats["prompt_tokens"] += sum(map(len, seqs))
        return out


def run_ecsp(samples, llm, log=print):
    """samples: dicts with id, sentence, context. Adds the official intermediate fields and raw outputs."""
    P = official_prompts()

    # Step 1: EDU segmentation of every context sentence (pooled over identical sentences)
    for s in samples:
        s["sentences"] = sent_tokenize(s["context"])
        s["tgt_sentence_pos"] = next((i for i, x in enumerate(s["sentences"])
                                      if x in s["sentence"] or s["sentence"] in x), -1)
    uniq = sorted({x for s in samples for x in s["sentences"]})
    raw1 = dict(zip(uniq, llm.generate([P.EDU_Segmentation_Prompt.format(x) for x in uniq])))
    log(f"step1 segmented {len(uniq)} sentences")
    for s in samples:
        s["raw_step1"] = [raw1[x] for x in s["sentences"]]
        s["EDUs_in_sentences"] = [parse_edus(raw1[x]) for x in s["sentences"]]
        s["EDUs_in_target_sentences"] = s["EDUs_in_sentences"][s["tgt_sentence_pos"]] if s["tgt_sentence_pos"] != -1 else []

    # Step 2: ambiguous EDU identification
    raw2 = llm.generate([P.EDU_Identification_Prompt.format(s["sentence"], numbered(s["EDUs_in_target_sentences"]))
                         for s in samples])
    for s, r in zip(samples, raw2):
        s["raw_step2"], s["Ambi_edus_in_tgt_sent"] = r, parse_edus(r)
    log(f"step2 ambiguous EDUs: {sum(len(s['Ambi_edus_in_tgt_sent']) for s in samples)} in {len(samples)} targets")

    # Step 3: relevant EDU selection, one call per ambiguous EDU
    jobs = [(s, a) for s in samples for a in s["Ambi_edus_in_tgt_sent"]]
    prompts = []
    for s, a in jobs:
        all_edus = numbered([e for sent in s["EDUs_in_sentences"] for e in sent])
        prompts.append(P.EDU_Selection_Prompt.format(s["context"], all_edus[:-1], s["sentence"], a))
    raw3 = llm.generate(prompts) if prompts else []
    for s in samples:
        s["raw_step3"], s["Relevant_EDUs"] = [], []
    for (s, a), r in zip(jobs, raw3):
        rel = [e for e in parse_edus(r) if e not in s["EDUs_in_target_sentences"]]
        head = s["EDUs_in_sentences"][0][0] if s["EDUs_in_sentences"] and s["EDUs_in_sentences"][0] else None
        if head is not None and head not in rel + s["EDUs_in_target_sentences"]:
            rel.append(head)  # official: the paragraph's first EDU is always added
        s["raw_step3"].append(r)
        s["Relevant_EDUs"].append(rel)
    log(f"step3 selection calls: {len(jobs)}")

    # Step 4: EDU decontextualisation, round r = the r-th ambiguous EDU of every target that has one
    for s in samples:
        s["raw_step4"], s["_cur"], s["_explicated"] = [], s["sentence"], None
    rounds = max((len(s["Ambi_edus_in_tgt_sent"]) for s in samples), default=0)
    for k in range(rounds):
        todo = [s for s in samples if len(s["Ambi_edus_in_tgt_sent"]) > k]
        outs = llm.generate([P.EDU_Decontextualisatoin_prompt.format(
            s["_cur"], s["Ambi_edus_in_tgt_sent"][k], numbered(s["Relevant_EDUs"][k])[:-1]) for s in todo])
        for s, r in zip(todo, outs):
            s["raw_step4"].append(r)
            e = parse_explicated(r)
            if e is not None:  # official: one variable carried across rounds, overwritten by any parsed line
                s["_explicated"] = e
            s["_cur"] = s["_explicated"] or s["_cur"]
        log(f"step4 round {k + 1}: {len(todo)} rewrites")
    for s in samples:
        s["Explicated_sentence"] = s.pop("_explicated") or s["sentence"]
        s.pop("_cur")
    return samples
