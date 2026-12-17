"""Encoder-based verifiers wrapped around their official code with local weights:
SummaC (ZS / Conv), FactCC (HF port), FactCG, AlignScore, HHEM, WeCheck, InFusE.
"""
from svb.common import ROOT, code_dir, model_dir
from svb.methods.base import Verifier, use_code


def nltk_sentences(text):
    import nltk
    return nltk.sent_tokenize(text) or [text]


# ---------------------------------------------------------------- SummaC
SUMMAC_CODE = code_dir("tingofurro__summac")
SUMMAC_CARDS = {"vitc": "tals/albert-xlarge-vitaminc-mnli", "vitc-base": "tals/albert-base-vitaminc-mnli",
                "vitc-only": "tals/albert-xlarge-vitaminc", "mnli": "roberta-large-mnli",
                "mnli-base": "microsoft/deberta-base-mnli",
                "anli": "ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli"}


def summac_module(backbones):
    use_code(SUMMAC_CODE)
    import summac.model_summac as ms
    for b in backbones:  # official model_map, hub ids replaced by local snapshots
        ms.model_map[b]["model_card"] = model_dir(SUMMAC_CARDS[b])
    return ms


ALBERT_CARDS = {"vitc", "vitc-base", "vitc-only"}  # the three share one spiece.model (md5 73e62ff8...)
ALBERT_V4_TOKENIZER = ROOT / "models/prepared/_converted/albert_spiece_73e62ff8_fast_tokenizer_tf4.38.2.json"


def albert_v4_tokenizer():
    """The ALBERT fast tokenizer as transformers 4.x built it (the official runs' default). transformers 5 rebuilds
    it from spiece.model without the Precompiled (nmt_nfkc) normalizer and with whitespace pre-splitting, which
    adds pieces such as 'u . ▁ s .' for 'U.S.' (186 of 197 pilot items read a sentence differently). The file
    was saved by AlbertTokenizerFast under transformers 4.38.2 (uv throwaway env, protobuf + sentencepiece)."""
    import tokenizers
    from transformers import PreTrainedTokenizerFast
    return PreTrainedTokenizerFast(tokenizer_object=tokenizers.Tokenizer.from_file(str(ALBERT_V4_TOKENIZER)),
                                   cls_token="[CLS]", sep_token="[SEP]", pad_token="<pad>", unk_token="<unk>",
                                   mask_token="[MASK]", model_max_length=512)


def batch_encode_plus_shim(tok):
    """transformers 5 removed batch_encode_plus, which the official SummaC code calls with sentence pairs.
    Its legacy truncation_strategy kwarg is dropped: with truncation=True, transformers 4.x already ignored it
    (longest_first), so the behaviour is unchanged.
    The transformers 5 ALBERT tokenizer no longer returns token_type_ids by default; without them the vitc
    NLI models treat the hypothesis as segment 0 and entailment collapses to NOT ENOUGH INFO, so they are
    requested explicitly (the official code forwards every returned key to the model)."""
    def f(pairs, **kw):
        kw.pop("truncation_strategy", None)
        kw.setdefault("return_token_type_ids", True)
        first, second = zip(*pairs)
        return tok(list(first), list(second), **kw)
    return f


class _SummaC(Verifier):
    max_doc_sents, n_rows = 100, None

    def score(self, items):
        scores = self.m.score([r["source"] for r in items], [r["summary"] for r in items])["scores"]
        return [{"score": float(s), "aux": {}} for s in scores]

    def coverage(self, r):
        """Share of source characters inside the first max_doc_sents sentences (official splitter)."""
        split = self.imager.split_sentences
        src = split(r["source"])
        total = sum(map(len, src)) or 1
        out = {"source_read_frac": sum(map(len, src[:self.max_doc_sents])) / total, "source_sents": len(src)}
        if self.n_rows:
            n = len(split(r["summary"]))
            out["summary_sents_kept_frac"] = min(1.0, self.n_rows / n) if n else 1.0
        return out

    def modules(self):
        return {"summac_nli": self.imager.model}

    def assets(self):
        return [self.imager.model_card]

    def code_paths(self):
        return [SUMMAC_CODE]


class SummaCZSOfficial(_SummaC):
    def __init__(self, backbone, max_doc_sents=100, granularity="sentence"):
        self.backbone, self.max_doc_sents, self.granularity = backbone, max_doc_sents, granularity

    def load(self):
        ms = summac_module([self.backbone])
        self.m = ms.SummaCZS(granularity=self.granularity, model_name=self.backbone, device="cuda", use_cache=False,
                             imager_load_cache=False, max_doc_sents=self.max_doc_sents)
        self.imager = self.m.imager
        self.imager.load_nli()
        if self.backbone in ALBERT_CARDS:
            self.imager.tokenizer = albert_v4_tokenizer()
        self.imager.tokenizer.batch_encode_plus = batch_encode_plus_shim(self.imager.tokenizer)


class SummaCConvOfficial(_SummaC):
    def load(self):
        ms = summac_module(["vitc"])
        self.m = ms.SummaCConv(models=["vitc"], bins="percentile", granularity="sentence", nli_labels="e",
                               device="cuda", start_file=f"{SUMMAC_CODE}/summac_conv_vitc_sent_perc_e.bin",
                               agg="mean", use_cache=False, imager_load_cache=False)
        self.imager = self.m.imagers[0]
        self.imager.load_nli()
        self.imager.tokenizer = albert_v4_tokenizer()
        self.imager.tokenizer.batch_encode_plus = batch_encode_plus_shim(self.imager.tokenizer)
        self.n_rows = self.m.n_rows

    def loaded(self):
        return [self.imager.model, self.m]

    def assets(self):
        return [self.imager.model_card, f"{SUMMAC_CODE}/summac_conv_vitc_sent_perc_e.bin"]


# ---------------------------------------------------------------- FactCC (HF port)
class FactCC(Verifier):
    """manueldeprada/FactCC: BERT-base classifier, label 0 = CORRECT. Official: one 512-token window
    (source truncated first, padded to 512). Chunked adapter: sentence-aligned source windows that fill the
    space left by the summary, max P(CORRECT) over windows."""

    MAX = 512

    def __init__(self, mode="official", batch_size=32):
        assert mode in ("official", "chunked")
        self.mode, self.batch_size = mode, batch_size

    def load(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.path = model_dir("manueldeprada/FactCC")
        self.tok = AutoTokenizer.from_pretrained(self.path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.path).cuda().eval()
        assert self.model.config.id2label[0].upper() == "CORRECT", self.model.config.id2label

    def _n(self, text):
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def _windows(self, r):
        if self.mode == "official":
            return [r["source"]]
        room = max(128, self.MAX - 3 - self._n(r["summary"]))
        windows, cur, size = [], [], 0
        for s in nltk_sentences(r["source"]):
            k = self._n(s)
            if cur and size + k > room:
                windows.append(" ".join(cur))
                cur, size = [], 0
            cur.append(s)
            size += k
        return windows + [" ".join(cur)] if cur else windows or [""]

    def score(self, items):
        torch = self.torch
        pairs = [(k, w, r["summary"]) for k, r in enumerate(items) for w in self._windows(r)]
        best = [0.0] * len(items)
        n_win = [0] * len(items)
        clipped = [False] * len(items)
        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i:i + self.batch_size]
            # only_first cannot shorten a pair whose summary alone overflows; those pairs fall back to longest_first
            long_sum = [self._n(s) > self.MAX - 3 - 16 for _, _, s in batch]
            enc = [self.tok(w, s, max_length=self.MAX, padding="max_length",
                            truncation="longest_first" if ls else "only_first") for (_, w, s), ls in zip(batch, long_sum)]
            ids = torch.tensor([e["input_ids"] for e in enc], device="cuda")
            mask = torch.tensor([e["attention_mask"] for e in enc], device="cuda")
            tt = torch.tensor([e["token_type_ids"] for e in enc], device="cuda")
            with torch.no_grad():
                p = self.model(input_ids=ids, attention_mask=mask, token_type_ids=tt).logits.softmax(-1)[:, 0].tolist()
            for (k, _, _), pk, ls in zip(batch, p, long_sum):
                best[k] = max(best[k], pk)
                n_win[k] += 1
                clipped[k] |= ls
        return [{"score": b, "aux": {"n_chunks": n, "summary_truncated": c}} for b, n, c in zip(best, n_win, clipped)]

    def coverage(self, r):
        if self.mode == "chunked":
            return {"source_read_frac": 1.0}
        room = max(0, self.MAX - 3 - self._n(r["summary"]))
        return {"source_read_frac": min(1.0, room / max(1, self._n(r["source"])))}

    def modules(self):
        return {"factcc": self.model}

    def assets(self):
        return [self.path]

    def work_counts(self, outputs):
        return {"source_chunks": sum(o["aux"]["n_chunks"] for o in outputs),
                "verification_units": sum(o["aux"]["n_chunks"] for o in outputs)}


# ---------------------------------------------------------------- FactCG
FACTCG_CODE = code_dir("derenlei__FactCG")


class FactCG(Verifier):
    """Official Inferencer.batch_inference (550-word source chunks, max over chunks) with local weights.
    granularity="sentence" is our adapter: each summary sentence is a hypothesis, min over sentences."""

    def __init__(self, granularity="summary", batch_size=32):
        assert granularity in ("summary", "sentence")
        self.granularity, self.batch_size = granularity, batch_size

    def load(self):
        import torch
        import torch.nn as nn
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
        use_code(FACTCG_CODE)
        from factcg.inference import Inferencer
        self.path = model_dir("yaxili96/FactCG-DeBERTa-v3-Large")
        inf = Inferencer.__new__(Inferencer)  # mirrors the official use_hf_ckpt branch of Inferencer.__init__
        inf.device = torch.device("cuda")
        config = AutoConfig.from_pretrained(self.path, num_labels=2, finetuning_task="text-classification")
        config.problem_type = "single_label_classification"
        inf.tokenizer = AutoTokenizer.from_pretrained(self.path, use_fast=True)
        inf.model = AutoModelForSequenceClassification.from_pretrained(self.path, config=config).to(inf.device)
        inf.use_hf_ckpt, inf.model_name = True, "microsoft/deberta-v3-large"
        inf.model.eval()
        inf.batch_size, inf.softmax = self.batch_size, nn.Softmax(dim=-1)
        inf.disable_progress_bar_in_inference, inf.verbose = False, False
        self.inf = inf

    def score(self, items):
        if self.granularity == "summary":
            scores, _ = self.inf.batch_inference([r["source"] for r in items], [r["summary"] for r in items])
            return [{"score": float(s), "aux": {}} for s in scores]
        owner, prem, hypo = [], [], []
        for k, r in enumerate(items):
            for s in nltk_sentences(r["summary"]):
                owner.append(k)
                prem.append(r["source"])
                hypo.append(s)
        scores, _ = self.inf.batch_inference(prem, hypo)
        out = [1.0] * len(items)
        for k, s in zip(owner, scores):
            out[k] = min(out[k], float(s))
        return [{"score": s, "aux": {}} for s in out]

    def coverage(self, r):
        return {"source_read_frac": 1.0, "n_chunks": len(self.inf.chunking_src(r["source"]))}

    def modules(self):
        return {"factcg": self.inf.model}

    def assets(self):
        return [self.path]

    def code_paths(self):
        return [FACTCG_CODE]


# ---------------------------------------------------------------- AlignScore
ALIGNSCORE_CODE = code_dir("yuh-zha__AlignScore")


class AlignScoreOfficial(Verifier):
    """Official Inferencer.nlg_eval (nli_sp: ~350-word source chunks x summary sentences, max then mean).

    Inferencer.__init__ is mirrored because it calls load_from_checkpoint on an instance, which
    pytorch-lightning 2.x forbids (1.x ignored the instance); the backbone path overrides the hub id saved in
    the checkpoint hyper-parameters."""

    def __init__(self, size, batch_size=32, mode="nli_sp"):
        self.size, self.batch_size, self.mode = size, batch_size, mode

    def load(self):
        import spacy
        import torch
        import torch.nn as nn
        import transformers
        if not hasattr(transformers, "AdamW"):  # imported (training only) by alignscore/model.py; gone in transformers 5
            transformers.AdamW = torch.optim.AdamW
        from transformers import AutoConfig, AutoTokenizer
        use_code(f"{ALIGNSCORE_CODE}/src")
        from alignscore.inference import Inferencer
        from alignscore.model import BERTAlignModel
        self.backbone = model_dir(f"FacebookAI/roberta-{self.size}")
        self.ckpt = f"{model_dir('yzha/AlignScore')}/AlignScore-{self.size}.ckpt"
        inf = Inferencer.__new__(Inferencer)
        inf.device = "cuda"
        inf.model = BERTAlignModel.load_from_checkpoint(checkpoint_path=self.ckpt, strict=False, weights_only=False,
                                                        model=self.backbone).to(inf.device)
        inf.model.eval()
        inf.batch_size = self.batch_size
        inf.config = AutoConfig.from_pretrained(self.backbone)
        inf.tokenizer = AutoTokenizer.from_pretrained(self.backbone)
        inf.spacy = spacy.load("en_core_web_sm")
        inf.loss_fct, inf.softmax = nn.CrossEntropyLoss(reduction="none"), nn.Softmax(dim=-1)
        inf.smart_type, inf.smart_n_metric = "smart-n", "f1"
        inf.disable_progress_bar_in_inference = False
        inf.nlg_eval_mode, inf.verbose = self.mode, False
        self.inf = inf

    def score(self, items):
        prem, hypo = [r["source"] for r in items], [r["summary"] for r in items]
        if self.mode == "nli":  # one pair per item, no splitting: P(aligned) from the 3-way head, as nli_sp uses
            scores = self.inf.inference(prem, hypo)[1].tolist()  # nli mode returns (None, P(aligned), None)
        else:
            scores = self.inf.nlg_eval(prem, hypo)[1].tolist()
        return [{"score": float(s), "aux": {}} for s in scores]

    def modules(self):
        return {"alignscore": self.inf.model.base_model}

    def loaded(self):
        return [self.inf.model]

    def assets(self):
        return [self.backbone, self.ckpt]

    def code_paths(self):
        return [ALIGNSCORE_CODE]


# ---------------------------------------------------------------- HHEM
HHEM = "vectara/hallucination_evaluation_model"


class HHEM21(Verifier):
    """HHEM-2.1-Open official predict(premise, hypothesis); its T5 tokenizer path is pointed at the local copy."""

    def __init__(self, batch_size=8):
        self.batch_size = batch_size

    def load(self):
        from safetensors.torch import load_file
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        self.path = model_dir(HHEM, "8e4a2e6e96c708cc76c2344f7e4757df2515292c")
        config = AutoConfig.from_pretrained(self.path, trust_remote_code=True)
        config.foundation = model_dir("google/flan-t5-base")
        # The remote class never calls post_init(), which transformers 5 from_pretrained requires; build it
        # directly and load the published weights (strictly, apart from tied-embedding aliases).
        cls = get_class_from_dynamic_module("modeling_hhem_v2.HHEMv2ForSequenceClassification", self.path)
        model = cls(config)
        missing, unexpected = model.load_state_dict(load_file(f"{self.path}/model.safetensors"), strict=False)
        assert not unexpected and all(k.endswith("embed_tokens.weight") for k in missing), (missing, unexpected)
        self.model = model.cuda().eval()

    def score(self, items):
        out = []
        for i in range(0, len(items), self.batch_size):
            batch = items[i:i + self.batch_size]
            out += [{"score": float(s), "aux": {}}
                    for s in self.model.predict([(r["source"], r["summary"]) for r in batch]).tolist()]
        return out

    def modules(self):
        return {"hhem": self.model.t5}

    def assets(self):
        return [self.path, self.model.config.foundation]


class HHEM10(Verifier):
    """HHEM-1.0-Open: DeBERTa-v3-base cross-encoder (sentence-transformers CrossEncoder semantics:
    one logit, sigmoid, pair truncated longest_first to 512)."""

    def __init__(self, batch_size=32):
        self.batch_size = batch_size

    def load(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.path = model_dir(HHEM, "58383384656cbaec2949a75a41f20e891e90a73b")
        self.tok = AutoTokenizer.from_pretrained(self.path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.path).cuda().eval()
        assert self.model.config.num_labels == 1

    def score(self, items):
        out = []
        for i in range(0, len(items), self.batch_size):
            batch = items[i:i + self.batch_size]
            enc = self.tok([r["source"] for r in batch], [r["summary"] for r in batch], truncation="longest_first",
                           max_length=512, padding=True, return_tensors="pt").to("cuda")
            with self.torch.no_grad():
                out += [{"score": float(s), "aux": {}} for s in self.model(**enc).logits[:, 0].sigmoid().tolist()]
        return out

    def coverage(self, r):
        n_src = len(self.tok(r["source"], add_special_tokens=False)["input_ids"])
        n_sum = len(self.tok(r["summary"], add_special_tokens=False)["input_ids"])
        budget = 512 - 3  # longest_first trims the longer side until the pair fits
        keep_src = min(n_src, budget - min(n_sum, budget // 2))
        return {"source_read_frac": keep_src / max(1, n_src)}

    def modules(self):
        return {"hhem": self.model}

    def assets(self):
        return [self.path]


# ---------------------------------------------------------------- WeCheck
class WeCheck(Verifier):
    """nightdessert/WeCheck model-card usage (ACL 2023): pair (premise=source, hypothesis=summary), one
    512-token window with the source truncated first, score = sigmoid(logit 0). The rest of a long source is
    not read (coverage reports how much was)."""

    MAX = 512

    def __init__(self, batch_size=32):
        self.batch_size = batch_size

    def load(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.path = model_dir("nightdessert/WeCheck")
        self.tok = AutoTokenizer.from_pretrained(self.path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.path).cuda().eval()

    def _n(self, text):
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def score(self, items):
        torch = self.torch
        out = []
        for i in range(0, len(items), self.batch_size):
            batch = items[i:i + self.batch_size]
            # only_first cannot shorten a pair whose summary alone overflows; those fall back to longest_first
            long_sum = [self._n(r["summary"]) > self.MAX - 3 - 16 for r in batch]
            enc = [self.tok(r["source"], r["summary"], max_length=self.MAX,
                            truncation="longest_first" if ls else "only_first") for r, ls in zip(batch, long_sum)]
            enc = self.tok.pad(enc, return_tensors="pt").to("cuda")
            with torch.no_grad():
                p = self.model(**enc).logits[:, 0].float().sigmoid().tolist()
            out += [{"score": s, "aux": {"summary_truncated": ls}} for s, ls in zip(p, long_sum)]
        return out

    def coverage(self, r):
        room = max(0, self.MAX - 3 - self._n(r["summary"]))
        return {"source_read_frac": min(1.0, room / max(1, self._n(r["source"])))}

    def modules(self):
        return {"wecheck": self.model}

    def assets(self):
        return [self.path]


# ---------------------------------------------------------------- InFusE
INFUSE_CODE = code_dir("HJZnlp__Infuse")


def lines_then_sentences(text):
    """Pre-segmented input for the official seg=0 path: newline blocks first, then NLTK punkt inside each."""
    import nltk
    return [s for block in text.split("\n") if block.strip() for s in nltk.sent_tokenize(block)] or [text]


class InFusE(Verifier):
    """Official INFUSE class (EACL 2024) with the official script defaults: NLI tals/albert-xlarge-vitaminc-mnli
    in fp16, reverse reasoning on. The per-sentence loop mirrors INFUSE.process_document_summary with
    pre-segmented input (its seg=0 path; seg=1 would segment with stanza, which is only imported, never run,
    here). Summary score = mean of the sentence scores (paper section 3, mean pooling)."""

    def __init__(self, reverse=True):
        self.rev = 1 if reverse else 0

    def load(self):
        import sys
        import types
        sys.modules.setdefault("stanza", types.ModuleType("stanza"))  # imported at module top, unused with seg=0
        use_code(f"{INFUSE_CODE}/src")
        import infuse
        self.ranges = infuse.generate_ranges
        self.path = model_dir("tals/albert-xlarge-vitaminc-mnli")
        self.m = infuse.INFUSE(self.path, device="cuda")
        self.m.tokenizer = albert_v4_tokenizer()
        self.m.tokenizer.batch_encode_plus = batch_encode_plus_shim(self.m.tokenizer)

    def _sentence(self, doc, sent):
        m = self.m
        sentence_score, best_ent, best_neu = -1, -1, 1000
        d2s, s2d = m.obtain_matrices(doc, sent)
        n_premises = 0
        for super_k_range in self.ranges(len(doc)):
            if sentence_score > 0:
                break
            premises = [m.build_premise(m.create_candidate_dict(d2s, s2d, len(doc), k), doc, k, self.rev)
                        for k in super_k_range]
            ent, neu = m.evaluate_batch_premises(premises, sent)
            n_premises += len(premises)
            for i, score_neu in enumerate(neu):
                if score_neu > best_neu:
                    sentence_score = best_ent
                    break
                best_neu, best_ent = score_neu, ent[i]
        return (best_ent if sentence_score == -1 else sentence_score), 2 * len(doc) + n_premises

    def score(self, items):
        out = []
        for r in items:
            doc = lines_then_sentences(r["source"])
            scored = [self._sentence(doc, s) for s in nltk_sentences(r["summary"])]
            out.append({"score": sum(s for s, _ in scored) / len(scored),
                        "aux": {"sentence_scores": [s for s, _ in scored], "nli_pairs": sum(n for _, n in scored)}})
        return out

    def modules(self):
        return {"infuse_nli": self.m.model}

    def assets(self):
        return [self.path]

    def code_paths(self):
        return [INFUSE_CODE]

    def work_counts(self, outputs):
        return {"verification_units": sum(o["aux"]["nli_pairs"] for o in outputs)}
