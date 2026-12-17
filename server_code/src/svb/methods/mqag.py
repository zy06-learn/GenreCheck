"""MQAG-Sum with the authors' HF implementation (selfcheckgpt/modeling_mqag.py) and local weights.

Questions + answers are sampled from the summary (G1, RACE or SQuAD), distractors from G2, and the Longformer
reader answers each question from the summary and from the source. Main score: 1 - mean total variation
(paper definition 0.5 * sum |p - q|); the package's own `total_variation` (max |p - q|) and the other
distances are kept in aux.

Departures from MQAG.score, all reported: sampling is seeded per item (reproducible regardless of batching);
an exception inside one item (e.g. a question with 5 options) fails that item only, with the error kept;
the mean runs over the questions actually generated (MQAG.score divides by the requested number and indexes
past the end when sampling yields fewer valid questions); an item with no valid question is a failure.
keep_question=True is our adapter: the official reader input is "<source> <s> <question>" truncated
longest_first at 4096 tokens, which drops the question itself once the source is long; the adapter cuts the
source instead so that the question and options always fit.
"""
import hashlib

from svb.common import code_dir, model_dir
from svb.methods.base import Verifier, seq2seq_modules, use_code

CODE = code_dir("potsawee__selfcheckgpt")
REPOS = {"generation1_race": "potsawee/t5-large-generation-race-QuestionAnswer",
         "generation1_squad": "potsawee/t5-large-generation-squad-QuestionAnswer",
         "generation2": "potsawee/t5-large-generation-race-Distractor",
         "answering": "potsawee/longformer-large-4096-answering-race"}
READER_MAX = 4096


class MQAGVerifier(Verifier):
    def __init__(self, g1="race", num_questions=10, keep_question=False):
        self.g1, self.num_questions, self.keep_question = g1, num_questions, keep_question

    def load(self):
        import numpy as np
        import torch
        use_code(CODE)
        import selfcheckgpt.modeling_mqag as mm
        from selfcheckgpt.utils import MQAGConfig, get_prob_distances
        self.np, self.torch, self.distances = np, torch, get_prob_distances
        self.paths = {}
        for field, repo in REPOS.items():  # hub ids in the official config -> local snapshots
            self.paths[field] = model_dir(repo)
            setattr(MQAGConfig, field, self.paths[field])
        if self.keep_question:
            official = mm.prepare_answering_input

            def keep_question_input(tokenizer, question, options, context, device, max_seq_length=READER_MAX):
                q = len(tokenizer(" " + tokenizer.bos_token + " " + question, add_special_tokens=False)["input_ids"])
                opt = max(len(tokenizer(o, add_special_tokens=False)["input_ids"]) for o in options)
                room = max(0, max_seq_length - q - opt - 16)  # 16: special tokens + re-tokenization slack
                ids = tokenizer(context, add_special_tokens=False)["input_ids"]
                if len(ids) > room:
                    context = tokenizer.decode(ids[:room])
                return official(tokenizer, question, options, context, device, max_seq_length)
            mm.prepare_answering_input = keep_question_input
        self.m = mm.MQAG(g1_model_type=self.g1, device=torch.device("cuda"))
        self.m._initialize_generation()
        self.m._initialize_answering()
        self.m.inti_generation = self.m.inti_answering = True

    def score(self, items):
        out = []
        for r in items:
            try:
                out.append(self._score_one(r))
            except Exception as e:  # e.g. G2 returned 4 distractors -> 5 options, which the 4-way reader rejects
                out.append({"score": None, "aux": {"error": f"{type(e).__name__}: {e}"[:300]}})
        return out

    def _score_one(self, r):
        np, torch = self.np, self.torch
        torch.manual_seed(int(hashlib.sha1(r["id"].encode()).hexdigest()[:8], 16))
        questions = self.m.generate(context=r["summary"], do_sample=True, num_questions=self.num_questions)
        if not questions:
            return {"score": None, "aux": {"n_questions": 0, "error": "no valid question generated"}}
        p_sum = self.m.answer(questions=questions, context=r["summary"])
        p_src = self.m.answer(questions=questions, context=r["source"])
        kl, ct, hl, tv_native = np.mean([self.distances(a, b) for a, b in zip(p_sum, p_src)], axis=0)
        tv_paper = float(np.mean(0.5 * np.abs(p_sum - p_src).sum(axis=1)))
        return {"score": 1.0 - tv_paper,
                "aux": {"n_questions": len(questions), "score_native_tv": 1.0 - float(tv_native),
                        "kl": float(kl), "counting": float(ct), "hellinger": float(hl)}}

    def coverage(self, r):
        """Approximate: assumes ~60 reader tokens for question, option and special tokens."""
        n = len(self.m.a_tokenizer(r["source"], add_special_tokens=False)["input_ids"])
        room = READER_MAX - 60
        return {"source_read_frac": min(1.0, room / max(1, n)),
                "question_dropped_by_truncation": (not self.keep_question) and n > room}

    def modules(self):
        return {**seq2seq_modules("g1", self.m.g1_model), **seq2seq_modules("g2", self.m.g2_model),
                "reader": self.m.a_model}

    def loaded(self):
        return [self.m.g1_model, self.m.g2_model, self.m.a_model]

    def assets(self):
        return [self.paths[k] for k in (f"generation1_{self.g1}", "generation2", "answering")]

    def code_paths(self):
        return [CODE]

    def work_counts(self, outputs):
        return {"generated_questions": sum(o["aux"].get("n_questions", 0) for o in outputs),
                "verification_units": 2 * sum(o["aux"].get("n_questions", 0) for o in outputs)}
