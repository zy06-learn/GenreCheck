import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from source_tracing import annotate, control_matches, summarize, v4
from table_plan import prepare


class FakeClient:
    def __init__(self, facts, trace, unresolved=False):
        self.facts = facts
        self.trace = trace
        self.unresolved = unresolved
        self.payloads = []

    def call(self, _sid, phase, _model, messages, _limit):
        payload = json.loads(messages[0]["content"].splitlines()[-1])
        self.payloads.append(payload)
        if phase.endswith("/split"):
            return json.dumps({"facts": self.facts, "unresolved_context": self.unresolved})
        return json.dumps(self.trace(payload))


def segment(uid, text, doc=0, order=0, speaker=None):
    return {"id": uid, "text": text, "doc": doc, "order": order, "start": 0,
            "tokens": len(text.split()), "turn": order, "speaker": speaker}


def item(units, task="summary", forms=("document",), **fields):
    return {
        "sample_id": "test/0", "release_id": "fixture", "genre": "test", "scenario": task,
        "setting": {"task": task, "source_forms": list(forms)}, "input_condition": "base",
        "binary_label": 1, "target_text": "Yes.", "units": units, "short_source": True,
        "candidate_order": [u["id"] for u in units], "source_tokens": sum(u["tokens"] for u in units),
        **fields,
    }


def reply(*, groups=(), context=()):
    return {"facts": [{"fact": 1, "groups": list(groups), "context_units": list(context)}]}


class SettingsTests(unittest.TestCase):
    def test_qa_cross_passage_keeps_query_out_of_evidence_and_label_unchanged(self):
        units = [segment("first", "Returns are accepted.", doc=0),
                 segment("second", "Bring a receipt.", doc=1)]
        question = "Can the charger be returned with a receipt?"
        client = FakeClient(["The charger can be returned with a receipt."], lambda p: reply(
            groups=[{"relation": "inference", "members": [
                {"id": p["source"][0]["id"], "quote": "Returns are accepted"},
                {"id": p["source"][1]["id"], "quote": "Bring a receipt"},
            ]}],
            context=[{"id": "question", "quote": "the charger"}],
        ))
        row = item(units, "qa", ("passages",), question=question, control={
            "expected_ids": ["first", "second"], "expected_status": "traced",
            "expected_context": [{"scope": "target_context", "id": "question"}],
        })
        result = annotate(client, row)
        self.assertEqual((result["status"], result["blocks"], result["binary_label"]), ("traced", 2, 1))
        self.assertEqual(result["source_set"], ["first", "second"])
        self.assertTrue(control_matches(result))
        self.assertEqual(client.payloads[0]["interpretation_context"], [{"id": "question", "text": question}])
        self.assertNotIn("binary_label", client.payloads[1])

    def test_transcript_context_is_exported_separately_and_does_not_count_toward_s2(self):
        units = [segment("prompt", "What about the permits?", speaker="Host"),
                 segment("answer", "We approved two.", order=1, speaker="Chair")]
        client = FakeClient(["The chair said they approved two permits."], lambda p: reply(
            groups=[{"relation": "compression", "members": [
                {"id": p["source"][1]["id"], "quote": "approved two"},
            ]}],
            context=[{"id": p["source"][0]["id"], "quote": "the permits"}],
        ))
        result = annotate(client, item(units, "summary", ("transcript",)))
        self.assertEqual(result["source_set"], ["answer"])
        self.assertEqual(result["facts"][0]["context_units"][0]["scope"], "source")
        with TemporaryDirectory() as temp, sqlite3.connect(":memory:") as db:
            db.executescript(v4.batch.RUN_SCHEMA)
            db.execute("INSERT INTO annotations VALUES (?,?)", ("test/0", json.dumps(result)))
            run_dir = Path(temp)
            summarize(db, run_dir)
            summarize(db, run_dir)
            self.assertEqual(json.loads((run_dir / "target_sources.jsonl").read_text())["unit_id"], "answer")
            self.assertEqual(json.loads((run_dir / "target_context_units.jsonl").read_text())["unit_id"], "prompt")

    def test_external_context_is_rejected_as_an_evidence_member(self):
        client = FakeClient(["A claim."], lambda _: reply(groups=[{
            "relation": "quotation", "members": [{"id": "topic", "quote": "A claim"}],
        }]))
        result = annotate(client, item([segment("source", "Other material.")],
                                       "topic_summary", ("transcript",), topic="A claim."))
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["source_set"], [])
        self.assertEqual(result["malformed_groups"], 1)

    def test_multiple_occurrences_use_the_minimum_block_union(self):
        units = [segment("first-only", "The permit passed.", doc=0),
                 segment("second-only", "It passed on Tuesday.", doc=1),
                 segment("shared", "The permit passed on Tuesday.", doc=2)]
        def trace(p):
            ids = [unit["id"] for unit in p["source"]]
            def group(index, quote):
                return {"relation": "quotation", "members": [{"id": ids[index], "quote": quote}]}
            return {"facts": [
                {"fact": 1, "groups": [group(0, "permit passed"), group(2, "permit passed")], "context_units": []},
                {"fact": 2, "groups": [group(1, "on Tuesday"), group(2, "on Tuesday")], "context_units": []},
            ]}
        result = annotate(FakeClient(["The permit passed.", "It passed on Tuesday."], trace),
                          item(units, "summary", ("documents",)))
        self.assertEqual((result["source_set"], result["blocks"]), (["shared"], 1))

    def test_no_facts_unresolved_and_invalid_are_distinct(self):
        row = item([segment("u0", "A claim.")])
        self.assertEqual(annotate(FakeClient([], None), row)["status"], "no_facts")
        self.assertEqual(annotate(FakeClient([], None, unresolved=True), row)["status"], "unresolved_context")
        self.assertEqual(annotate(FakeClient([None], None), row)["status"], "unknown")
        self.assertEqual(annotate(FakeClient(["A claim."], lambda _: {"facts": []}), row)["status"], "unknown")
        self.assertEqual(annotate(FakeClient(["A claim."], lambda _: reply()), row)["status"], "untraced")


class TablePlanTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.write("targets", {
            "sample_id": "fixture/1", "parent_id": "output/1", "target": "Yes.",
            "target_span": [12, 16], "context": {"type": "question", "text": "Can I stay?"},
            "source_id": "source/1", "source_cluster_id": "cluster/1",
            "label": 0, "native_label": "Complete", "label_origin": "native_sentence",
            "genre": "test", "setting": {"task": "qa", "source_forms": ["passages"]},
            "dataset": "fixture", "original_split": "test",
        })
        self.write("sources", {
            "source_id": "source/1", "source_cluster_id": "cluster/1", "source_tokens": 4,
            "documents": [{"document_id": "one", "text": "You may stay."}],
        })
        self.write("source_units", {
            "unit_id": "unit/1", "source_id": "source/1", "document_order": 0, "unit_order": 0,
            "char_span": [0, 13], "text": "You may stay.", "tokens": 4,
        })
        self.write("outputs", {"parent_id": "output/1", "output": "An example. Yes.", "prefix_available": True})
        self.write("target_aliases", {"sample_id": "fixture/2", "representative_id": "fixture/1",
                                      "label": 0, "dataset": "fixture", "original_split": "test"})

    def write(self, table, row):
        (self.data / f"{table}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    def test_bridge_supplies_only_prior_output_in_prefix_condition_and_maps_base_alias(self):
        for condition in ("base", "with_prefix"):
            run_dir = self.root / condition
            manifest = prepare(self.data, run_dir, condition, "fixture_all")
            self.assertEqual(manifest["unique_targets"], 1)
            self.assertEqual(manifest["plan_sha256"], v4.batch.file_hash(run_dir / "plan.sqlite"))
            with v4.batch.read_only(run_dir / "plan.sqlite") as db:
                payload = json.loads(db.execute("SELECT item_json FROM items").fetchone()[0])
                aliases = db.execute("SELECT sample_id FROM target_map ORDER BY sample_id").fetchall()
            self.assertEqual(payload["question"], "Can I stay?")
            if condition == "base":
                self.assertIsNone(payload["output_prefix"])
                self.assertEqual(aliases, [("fixture/1",), ("fixture/2",)])
            else:
                self.assertEqual(payload["output_prefix"], "An example. ")
                self.assertEqual(aliases, [("fixture/1",)])
        with self.assertRaises(FileExistsError):
            prepare(self.data, self.root / "base", "base", "fixture_all")

    def test_bridge_rejects_a_source_unit_from_some_other_text(self):
        self.write("source_units", {
            "unit_id": "unit/1", "source_id": "source/1", "document_order": 0, "unit_order": 0,
            "char_span": [0, 13], "text": "You must go.", "tokens": 4,
        })
        with self.assertRaisesRegex(ValueError, "text span"):
            prepare(self.data, self.root / "bad", "base", "fixture_all")


if __name__ == "__main__":
    unittest.main()
