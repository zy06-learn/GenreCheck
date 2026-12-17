import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import source_tracing_v51 as v51


def unit(i, text):
    return {"id": f"u{i}", "doc": 0, "order": i, "turn": None, "speaker": None, "text": text,
            "start": i * 100, "end": i * 100 + len(text), "tokens": len(text.split())}


def row(units):
    return {"sample_id": "fixture", "release_id": "fixture", "genre": "reports", "scenario": "summary",
            "setting": {"task": "summary", "source_forms": ["document"]}, "input_condition": "base",
            "target_text": "Target.", "question": None, "topic": None, "output_prefix": None, "control": None,
            "binary_label": 0, "units": units, "short_source": True,
            "candidate_order": [u["id"] for u in units], "source_tokens": sum(u["tokens"] for u in units)}


class Stub:
    def __init__(self, facts, find, omission=None, pending=()):
        self.facts, self.find, self.omission, self.pending, self.calls = facts, find, omission, pending, []

    def call(self, sample_id, phase, model, messages, max_tokens, extra=None):
        self.calls.append(phase)
        assert extra["output_config"]["format"]["type"] == "json_schema"
        payload = json.loads(messages[0]["content"].rsplit("\n", 1)[1])
        if any(p in phase for p in self.pending):
            raise v51.batch.Pending
        if phase.endswith("/split"):
            return json.dumps({"facts": self.facts})
        if "/find/" in phase:
            return json.dumps({"facts": self.find(payload)})
        return json.dumps({"facts": self.omission(payload) if self.omission else
                           [{"fact": f["fact"], "units": []} for f in payload["facts"]]})


def cid(payload, needle):
    return next(u["id"] for u in payload["source"] if needle in u["text"])


def fact(text, needs=()):
    return {"text": text, "needs_context": list(needs)}


def found(fact_no, units, context=()):
    return {"fact": fact_no, "units": units, "context_units": list(context), "unresolved": False}


def u(i, quote, relation="compression", coverage="full"):
    return {"id": i, "quote": quote, "relation": relation, "coverage": coverage}


class V51Tests(unittest.TestCase):
    def test_source_set_is_every_listed_unit_and_redundancy_is_derived(self):
        units = [unit(1, "Kim moved to approve $2 million for the park."), unit(2, "Lee seconded."),
                 unit(3, "The motion passed."), unit(4, "Noise here."),
                 unit(5, "To repeat, the $2 million park budget was approved.")]
        def find(p):
            return [found(1, [u(cid(p, "motion passed"), "motion passed", "inference", "part"),
                              u(cid(p, "Kim moved"), "approve $2 million for the park", "inference", "part")]),
                    found(2, [u(cid(p, "Kim moved"), "$2 million"), u(cid(p, "To repeat"), "$2 million park budget")])]
        stub = Stub([fact("The park budget was approved."), fact("The budget was $2 million.")], find,
                    omission=lambda p: [{"fact": 1, "units": [u(cid(p, "To repeat"), "park budget was approved")]},
                                        {"fact": 2, "units": []}])
        out = v51.annotate(stub, row(units))
        self.assertEqual((out["status"], out["source_set"]), ("traced", ["u1", "u3", "u5"]))
        self.assertEqual((out["blocks"], out["redundant_facts"], out["n_found_by_omission"]), (3, 1, 1))
        self.assertEqual(out["blocks_one_place_per_fact"], 1)

    def test_quote_with_wrong_id_is_relocated(self):
        units = [unit(1, "What?"), unit(2, "The doors open and close on their own."), unit(3, "Susan worries.")]
        stub = Stub([fact("The doors open by themselves.")],
                    lambda p: [found(1, [u(cid(p, "What?"), "doors open and close on their own")])])
        out = v51.annotate(stub, row(units))
        self.assertEqual((out["source_set"], out["relocated"], out["malformed"]), (["u2"], 1, 0))

    def test_ellipsis_and_cross_unit_quotes(self):
        units = [unit(1, "And I'm not a pirate."), unit(2, "I'm Starrett Blade."),
                 unit(3, "Despite the notable limitations of a failed study, the Division considers the data useful.")]
        stub = Stub([fact("He is not a pirate."), fact("The Division considers the data useful.")],
                    lambda p: [found(1, [u(cid(p, "pirate"), "And I'm not a pirate. I'm Starrett Blade.")]),
                               found(2, [u(cid(p, "Despite"), "Despite the notable limitations ... the Division considers")])])
        out = v51.annotate(stub, row(units))
        self.assertEqual((out["source_set"], out["malformed"]), (["u1", "u3"], 0))

    def test_ambiguous_quote_is_dropped(self):
        units = [unit(1, "The vote passed today."), unit(2, "The vote passed today.")]
        stub = Stub([fact("The vote passed.")], lambda p: [found(1, [u("c9", "The vote passed today")])])
        out = v51.annotate(stub, row(units))
        self.assertEqual((out["status"], out["malformed"]), ("untraced", 1))

    def test_split_context_flags_do_not_decide_status(self):
        units = [unit(1, "Kai handed Nora the key.")]
        stub = Stub([fact("He handed her the key.", ["He", "her"])],
                    lambda p: [found(1, [u(cid(p, "handed"), "handed Nora the key")])])
        out = v51.annotate(stub, row(units))
        self.assertEqual((out["status"], out["facts"][0]["needs_context"]), ("traced", ["He", "her"]))

    def test_all_windows_are_requested_in_one_round(self):
        units = [unit(i, f"Sentence number {i} about the council budget vote.") for i in range(1, 9)]
        old, v51.WINDOW_BYTES = v51.WINDOW_BYTES, 400
        try:
            stub = Stub([fact("The council voted.")], None, pending=("/find/",))
            with self.assertRaises(v51.batch.Pending):
                v51.annotate(stub, row(units))
            self.assertGreater(len([p for p in stub.calls if "/find/" in p]), 1)
        finally:
            v51.WINDOW_BYTES = old


if __name__ == "__main__":
    unittest.main()
