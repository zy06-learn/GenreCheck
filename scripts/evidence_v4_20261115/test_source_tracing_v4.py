import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import source_tracing_v4 as v4


def unit(i, text, doc=0):
    return {"id": f"u{i}", "doc": doc, "turn": None, "speaker": None, "order": i, "text": text,
            "start": i * 100, "end": i * 100 + len(text), "tokens": len(text.split())}


def row(units, facts_reply, trace_reply):
    return dict(sample_id="fixture", release_id="fixture", genre="reports", scenario="test", binary_label=0,
                target_text="The district issued 40 permits in 2021.", question=None, topic=None,
                units=units, short_source=True, candidate_order=[u["id"] for u in units],
                rule_support_ids=[]), facts_reply, trace_reply


class Stub:
    def __init__(self, facts_reply, trace_reply):
        self.facts_reply, self.trace_reply, self.calls = facts_reply, trace_reply, []

    def call(self, sample_id, phase, model, messages, max_tokens):
        self.calls.append(phase)
        if phase == "v4/split":
            return self.facts_reply
        payload = json.loads(messages[0]["content"].split("\n")[-1])
        return self.trace_reply(payload["source"])


def by_text(source, needle):
    return next(u["id"] for u in source if needle in u["text"])


def run(units, facts, trace):
    item, facts_reply, trace_reply = row(units, json.dumps({"facts": facts}), trace)
    return v4.annotate(Stub(facts_reply, trace_reply), item)


class V4Tests(unittest.TestCase):
    def test_traced_fact_groups_compose_the_source_set(self):
        units = [unit(1, "The district issued 25 residential permits."), unit(2, "It also issued 15 commercial permits."),
                 unit(3, "Fees rose."), unit(4, "All permits were issued in 2021.")]
        def trace(source):
            a, b, d = (by_text(source, w) for w in ("25 residential", "15 commercial", "in 2021"))
            return json.dumps({"facts": [
                {"fact": 1, "groups": [{"relation": "inference", "members": [{"id": a, "quote": "25 residential"},
                                                                              {"id": b, "quote": "15 commercial"}]}]},
                {"fact": 2, "groups": [{"relation": "quotation", "members": [{"id": d, "quote": "in 2021"}]}]}]})
        out = run(units, ["The district issued 40 permits.", "The permits were issued in 2021."], trace)
        self.assertEqual(out["status"], "traced")
        self.assertEqual(out["source_set"], ["u1", "u2", "u4"])
        self.assertEqual(out["blocks"], 2)

    def test_alternative_places_choose_fewest_blocks(self):
        units = [unit(1, "Permits: 40 in total."), unit(2, "Noise."), unit(3, "They were issued in 2021."),
                 unit(4, "In 2021 the district issued 40 permits.")]
        def trace(source):
            p1, p3, p4 = (by_text(source, w) for w in ("40 in total", "issued in 2021", "In 2021 the district"))
            return json.dumps({"facts": [
                {"fact": 1, "groups": [{"relation": "quotation", "members": [{"id": p1, "quote": "40 in total"}]},
                                       {"relation": "quotation", "members": [{"id": p4, "quote": "40 permits"}]}]},
                {"fact": 2, "groups": [{"relation": "quotation", "members": [{"id": p3, "quote": "in 2021"}]},
                                       {"relation": "quotation", "members": [{"id": p4, "quote": "In 2021"}]}]}]})
        out = run(units, ["The district issued 40 permits.", "The permits were issued in 2021."], trace)
        self.assertEqual(out["source_set"], ["u4"])

    def test_absent_fact_and_bad_quote(self):
        units = [unit(1, "The district issued 40 permits."), unit(2, "Fees rose.")]
        def trace(source):
            p = by_text(source, "40 permits")
            return json.dumps({"facts": [
                {"fact": 1, "groups": [{"relation": "quotation", "members": [{"id": p, "quote": "40 permits"}]},
                                       {"relation": "quotation", "members": [{"id": p, "quote": "not in unit"}]}]},
                {"fact": 2, "groups": []}]})
        out = run(units, ["The district issued 40 permits.", "The permits were issued in 2021."], trace)
        self.assertEqual((out["status"], out["n_absent"], out["malformed_groups"]), ("partly_traced", 1, 1))
        self.assertEqual(out["source_set"], ["u1"])

    def test_conflict_units_are_sources(self):
        units = [unit(1, "The committee rejected Motion K by a 4-3 vote.")]
        def trace(source):
            return json.dumps({"facts": [{"fact": 1, "groups": [{"relation": "conflict", "members": [
                {"id": source[0]["id"], "quote": "rejected Motion K"}]}]}]})
        out = run(units, ["The committee passed Motion K."], trace)
        self.assertEqual((out["status"], out["source_set"]), ("traced", ["u1"]))

    def test_quote_matching_ignores_whitespace_and_repeats(self):
        u = unit(1, "jump ability \n ( jump test ) was assessed , after the 45  min session , and after the session .")
        span = v4.locate({"id": "u1", "quote": "after the 45 min session"}, {"u1": u})
        self.assertEqual(u["text"][span["start"] - u["start"]:span["end"] - u["start"]], "after the 45  min session")
        self.assertEqual(v4.locate({"id": "u1", "quote": "the session"}, {"u1": u})["id"], "u1")
        self.assertEqual(v4.locate({"id": "u1", "quote": "Jump test) was assessed, after"}, {"u1": u})["id"], "u1")
        with self.assertRaises(ValueError):
            v4.locate({"id": "u1", "quote": "not there"}, {"u1": u})

    def test_unparseable_reply_is_unknown_and_prose_before_json_parses(self):
        units = [unit(1, "The district issued 40 permits.")]
        out = run(units, ["The district issued 40 permits."], lambda source: "not json")
        self.assertEqual(out["status"], "unknown")
        self.assertEqual(v4.parse_facts('Here you go: {"facts": ["A."]}'), ["A."])


if __name__ == "__main__":
    unittest.main()
