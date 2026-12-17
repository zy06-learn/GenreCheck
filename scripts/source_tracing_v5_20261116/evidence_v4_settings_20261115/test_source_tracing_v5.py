import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import source_tracing_v5 as v5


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
    """Answers each stage from a function of the payload; records phases and schemas."""

    def __init__(self, facts, find, omission=None, minimize=None, pending=()):
        self.facts, self.find, self.omission, self.minimize = facts, find, omission, minimize
        self.pending, self.calls = pending, []

    def call(self, sample_id, phase, model, messages, max_tokens, extra=None):
        self.calls.append(phase)
        assert extra["output_config"]["format"]["type"] == "json_schema"
        payload = json.loads(messages[0]["content"].rsplit("\n", 1)[1])
        if any(p in phase for p in self.pending):
            raise v5.batch.Pending
        if phase.endswith("/split"):
            return json.dumps({"facts": self.facts})
        if "/find/" in phase:
            return json.dumps({"facts": self.find(payload)})
        if "/omission/" in phase:
            return json.dumps({"facts": self.omission(payload) if self.omission else
                               [{"fact": f["fact"], "units": []} for f in payload["facts"]]})
        return json.dumps({"facts": self.minimize(payload) if self.minimize else []})


def cid(payload, needle):
    return next(u["id"] for u in payload["source"] if needle in u["text"])


def fact(text, needs=()):
    return {"text": text, "needs_context": list(needs)}


def found(fact_no, units, context=(), unresolved=False):
    return {"fact": fact_no, "units": units, "context_units": list(context), "unresolved": unresolved}


def u(i, quote, relation="compression", coverage="full"):
    return {"id": i, "quote": quote, "relation": relation, "coverage": coverage}


class V5Tests(unittest.TestCase):
    def test_omission_adds_restatement_as_alternative(self):
        units = [unit(1, "The audit found weak controls in three agencies."), unit(2, "Noise here."),
                 unit(3, "As noted above, audits found weak controls.")]
        stub = Stub([fact("Audits found weak controls.")],
                    lambda p: [found(1, [u(cid(p, "three agencies"), "found weak controls")])],
                    omission=lambda p: [{"fact": 1, "units": [u(cid(p, "As noted"), "audits found weak controls",
                                                                  "quotation")]}])
        out = v5.annotate(stub, row(units))
        self.assertEqual((out["status"], out["source_set"], out["blocks"]), ("traced", ["u3"], 1))
        self.assertEqual((out["n_found_by_omission"], out["redundant_facts"]), (1, 1))

    def test_partial_units_are_minimized(self):
        units = [unit(1, "The district issued 25 residential permits."), unit(2, "Fees rose."),
                 unit(3, "It also issued 15 commercial permits.")]
        def find(p):
            return [found(1, [u(cid(p, "25 residential"), "25 residential", "inference", "part"),
                              u(cid(p, "15 commercial"), "15 commercial", "inference", "part")])]
        def minimize(p):
            return [{"fact": 1, "groups": [{"members": [x["id"] for x in p["facts"][0]["units"]]}]}]
        stub = Stub([fact("The district issued 40 permits.")], find, minimize=minimize)
        out = v5.annotate(stub, row(units))
        self.assertEqual((out["status"], out["source_set"], out["blocks"]), ("traced", ["u1", "u3"], 2))
        self.assertEqual(out["facts"][0]["groups"][0]["kind"], "minimized")

    def test_insufficient_partial_units_still_locate(self):
        units = [unit(1, "The committee met on Monday."), unit(2, "Fees rose.")]
        stub = Stub([fact("The committee approved the plan on Monday.")],
                    lambda p: [found(1, [u(cid(p, "met on Monday"), "on Monday", "compression", "part")])])
        out = v5.annotate(stub, row(units))
        self.assertEqual((out["status"], out["source_set"], out["facts"][0]["status"]),
                         ("partly_traced", ["u1"], "partial"))

    def test_split_context_flags_do_not_decide_status(self):
        units = [unit(1, "Kai handed Nora the key.")]
        stub = Stub([fact("He handed her the key.", ["He", "her"])],
                    lambda p: [found(1, [u(cid(p, "handed"), "handed Nora the key")])])
        out = v5.annotate(stub, row(units))
        self.assertEqual((out["status"], out["n_unresolved_after_source"]), ("traced", 0))
        self.assertEqual(out["facts"][0]["needs_context"], ["He", "her"])

    def test_unparseable_reply_is_unknown(self):
        units = [unit(1, "Kai handed Nora the key.")]
        class Broken(Stub):
            def call(self, sample_id, phase, model, messages, max_tokens, extra=None):
                return "not json" if "/find/" in phase else super().call(sample_id, phase, model, messages, max_tokens, extra)
        out = v5.annotate(Broken([fact("Kai handed Nora the key.")], None), row(units))
        self.assertEqual(out["status"], "unknown")

    def test_all_windows_are_requested_in_one_round(self):
        units = [unit(i, f"Sentence number {i} about the council budget vote.") for i in range(1, 9)]
        old, v5.WINDOW_BYTES = v5.WINDOW_BYTES, 400
        try:
            stub = Stub([fact("The council voted.")], None, pending=("/find/",))
            with self.assertRaises(v5.batch.Pending):
                v5.annotate(stub, row(units))
            finds = [p for p in stub.calls if "/find/" in p]
            self.assertGreater(len(finds), 1)
        finally:
            v5.WINDOW_BYTES = old


if __name__ == "__main__":
    unittest.main()
