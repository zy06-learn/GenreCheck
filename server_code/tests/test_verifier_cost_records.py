import importlib.util
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("cost", Path(__file__).parents[1]/"scripts/verifier_cost_records.py")
cost = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cost)


class Clock:
    value = 0.0
    def __call__(self):
        return self.value


class CostTests(unittest.TestCase):
    def make(self, records, clock, **kwargs):
        return cost.BatchCost(run_id="fixture", config_id="cpu-fixture", batch_id="b0",
                              sample_ids=["a", "b"], emit=records.append, clock=clock, **kwargs)

    def test_total_includes_unstaged_work_and_unknown_is_not_zero(self):
        records, clock = [], Clock()
        with self.make(records, clock) as batch:
            clock.value = 1
            with batch.stage("verify"):
                clock.value = 4
                batch.add_counts(model_forward_calls=2, model_input_tokens=10)
            clock.value = 6
            batch.set_sample_statuses({"a":"ok", "b":"ok"})
        r = records[0]
        self.assertEqual(r["batch_elapsed_s"], 6)
        self.assertEqual(r["stages"][0]["elapsed_s"], 3)
        self.assertEqual(r["amortized_s_per_attempt"], 3)
        self.assertIsNone(r["memory_end"])
        self.assertIsNone(r["counters"]["generated_claims"])
        self.assertEqual(r["batch_status"], "ok")

    def test_failure_is_logged_and_propagated_without_success_imputation(self):
        records, clock = [], Clock()
        with self.assertRaisesRegex(ValueError, "fixture failure"):
            with self.make(records, clock) as batch:
                with batch.stage("verify"):
                    clock.value = 5
                    raise ValueError("fixture failure")
        self.assertEqual(records[0]["batch_status"], "error")
        self.assertEqual(records[0]["stages"][0]["exception_type"], "ValueError")
        self.assertIsNone(records[0]["succeeded_count"])

    def test_partial_batch_cost_keeps_failed_attempts(self):
        records, clock = [], Clock()
        with self.make(records, clock) as batch:
            clock.value = 4
            batch.set_sample_statuses({"a":"ok", "b":"oom"})
        self.assertEqual(records[0]["amortized_s_per_attempt"], 2)
        self.assertEqual(records[0]["amortized_s_per_success"], 4)
        self.assertEqual(records[0]["batch_status"], "partial_or_unknown")

    def test_callbacks_reset_peaks_and_synchronize(self):
        events, records, clock = [], [], Clock()
        with self.make(records, clock, synchronize=lambda:events.append("sync"),
                       reset_gpu_peak=lambda:events.append("reset"),
                       memory_snapshot=lambda:{"mock_allocated_bytes":123}) as batch:
            with batch.stage("verify"):
                clock.value = 2
        self.assertEqual(events, ["sync", "reset", "sync", "sync", "sync"])
        self.assertEqual(records[0]["memory_end"]["mock_allocated_bytes"], 123)
        self.assertEqual(records[0]["timing_mode"], "cuda_synchronized_wall")

    def test_sync_failure_does_not_hide_pipeline_exception(self):
        records, clock, calls = [], Clock(), []
        def sync():
            calls.append(1)
            if len(calls) > 2:
                raise RuntimeError("mock CUDA failure")
        with self.assertRaises(ValueError):
            with self.make(records, clock, synchronize=sync) as batch:
                with batch.stage("verify"):
                    clock.value = 2
                    raise ValueError("pipeline failure")
        self.assertFalse(records[0]["measurement_valid"])
        self.assertEqual(records[0]["exception_type"], "ValueError")

    def test_nested_stages_and_bad_counters_rejected(self):
        records, clock = [], Clock()
        with self.make(records, clock) as batch:
            with batch.stage("outer"):
                with self.assertRaises(RuntimeError):
                    with batch.stage("inner"):
                        pass
            with self.assertRaises(ValueError):
                batch.add_counts(model_forward_calls=True)
            with self.assertRaises(ValueError):
                batch.set_sample_statuses({"a":"ok"})

    def test_jsonl_append_preserves_earlier_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"cost.jsonl"
            emit = cost.jsonl_emitter(path)
            emit({"fixture":1})
            emit({"fixture":2})
            self.assertEqual(len(path.read_text().splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
