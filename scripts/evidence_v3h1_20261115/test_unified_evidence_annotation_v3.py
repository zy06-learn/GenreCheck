import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import unified_evidence_annotation_v3 as evidence


class Stub:
    """Proposals quote the first word of each unit; judges answer from the number of evidence units."""

    def __init__(self, judge_reply=None):
        self.calls = []
        self.judge_reply = judge_reply

    def call(self, sample_id, phase, model, messages, max_tokens):
        payload = json.loads(messages[0]["content"].split("\n", 1)[1])
        units = payload["source"]
        self.calls.append((phase, model, units))
        if "proposal" in phase:
            return json.dumps({"search": "located", "sets": [{
                "stance": "support",
                "members": [{"id": u["id"], "quote": u["text"].split()[0]} for u in units],
            }]})
        evidence_units = [u for u in units if u.get("role") == "evidence"]
        if self.judge_reply is not None:
            return json.dumps(self.judge_reply(model, evidence_units))
        return json.dumps({"verdict": "support" if len(evidence_units) == 2 else "not_supported"})


def unit(i, text, doc=0, position=None, speaker=None):
    return {"id": f"u{i}", "doc": doc, "turn": None, "speaker": speaker,
            "order": i if position is None else position, "text": text,
            "start": i * 100, "end": i * 100 + len(text), "tokens": len(text.split()),
            "fingerprint": str(i), "slots": evidence.slots(text, []), "words": evidence.words(text)}


def row(units, binary_label=0, candidates=None):
    return dict(sample_id="fixture", genre="meetings", scenario="test", binary_label=binary_label,
                target_text="The motion took effect.", question=None, topic=None, units=units,
                short_source=True, candidate_order=candidates or [u["id"] for u in units], rule_support_ids=[])


class V3Tests(unittest.TestCase):
    def test_slot_overlap_does_not_confirm_role_swap(self):
        source = unit(1, "Alice received $20 from Bob.")
        text = "Bob received $20 from Alice."
        target = dict(text=text, slots=evidence.slots(text, []), words=evidence.words(text))
        self.assertFalse(evidence.direct_support(target, source))

    def test_judges_read_full_units_with_preceding_context(self):
        units = [unit(1, "Chair: Next item is Motion K."), unit(2, "Kim: I move to pass it."),
                 unit(3, "Chair: Motion K passed and takes effect today.")]
        def reply(model, ev):
            texts = " ".join(u["text"] for u in ev)
            return {"verdict": "support" if "move" in texts and "passed" in texts else "not_supported",
                    "uncovered": []}
        api = Stub(judge_reply=reply)
        out = evidence.annotate(api, row(units, candidates=["u2", "u3", "u1"]))
        self.assertEqual(out["reference_status"], "supported")
        self.assertEqual({m["id"] for m in out["primary_set"]["members"]}, {"u2", "u3"})
        want = {"Kim: I move to pass it.", "Chair: Motion K passed and takes effect today."}
        first_check = next(u for phase, _, u in api.calls if phase.endswith("/delete")
                           and {x["text"] for x in u if x["role"] == "evidence"} == want)
        texts = {u["text"]: u["role"] for u in first_check}
        # full unit text, not the one-word quote
        self.assertEqual(texts["Kim: I move to pass it."], "evidence")
        self.assertEqual(texts["Chair: Next item is Motion K."], "context")
        self.assertEqual({m for p, m, _ in api.calls if "proposal" in p}, set(evidence.MODELS))

    def test_partial_without_uncovered_counts_as_support(self):
        verdict, detail = evidence.parse_verdict(json.dumps({"verdict": "partial", "uncovered": []}))
        self.assertEqual((verdict, detail["raw"]), ("support", "partial"))
        verdict, detail = evidence.parse_verdict(json.dumps({"verdict": "partial", "uncovered": ["took effect"]}))
        self.assertEqual(verdict, "partial")
        self.assertEqual(evidence.parse_verdict("not json")[0], "parse_error")

    def test_unsupported_target_gets_anchor_set(self):
        units = [unit(1, "Kim moved to pass Motion K."), unit(2, "The vote was postponed.")]
        api = Stub(judge_reply=lambda model, ev: {"verdict": "partial", "uncovered": ["the motion took effect"]})
        out = evidence.annotate(api, row(units, binary_label=1))
        self.assertEqual(out["reference_status"], "anchored")
        self.assertIsNone(out["primary_set"])
        self.assertEqual({m["id"] for m in out["anchor_set"]["members"]}, {"u1", "u2"})
        self.assertEqual(set(out["anchor_set"]["uncovered"]), set(evidence.MODELS))

    def test_supported_set_for_unsupported_label_stays_unknown(self):
        units = [unit(1, "The motion passed."), unit(2, "Passed motions take effect.")]
        out = evidence.annotate(Stub(), row(units, binary_label=1))
        self.assertEqual(out["reference_status"], "unknown")
        self.assertIsNone(out["primary_set"])

    def test_no_supported_information_is_not_found(self):
        units = [unit(1, "The weather was cold."), unit(2, "Lunch was served.")]
        api = Stub(judge_reply=lambda model, ev: {"verdict": "not_supported", "uncovered": ["the motion took effect"]})
        out = evidence.annotate(api, row(units))
        self.assertEqual(out["reference_status"], "not_found")

    def test_groups_of_eight_units_accepted_nine_rejected(self):
        units = [unit(i, f"Statement number {i} here.") for i in range(1, 10)]
        blinded = evidence.blind_units(units)
        eight = json.dumps({"search": "located", "sets": [{"stance": "support", "members": [
            {"id": u["id"], "quote": u["text"]} for u in blinded[:8]]}]})
        nine = json.dumps({"search": "located", "sets": [{"stance": "support", "members": [
            {"id": u["id"], "quote": u["text"]} for u in blinded]}]})
        self.assertEqual(len(evidence.proposed(eight, blinded)[0]), 1)
        groups, malformed, _, _ = evidence.proposed(nine, blinded)
        self.assertEqual((len(groups), malformed), (0, 1))


if __name__ == "__main__":
    unittest.main()
