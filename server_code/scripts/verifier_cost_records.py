"""Batch/stage wall-cost records. No model imports, downloads, or GPU startup."""
import json
import math
import time
from contextlib import contextmanager
from datetime import datetime, timezone

COUNTERS = (
    "source_chunks", "verification_units", "generated_claims", "generated_questions",
    "model_forward_calls", "model_examples", "model_input_tokens",
    "padded_model_input_tokens", "model_output_tokens",
)


def jsonl_emitter(path):
    """Append records; callers use a unique per-run, per-process path."""
    def emit(record):
        payload = json.dumps(record, ensure_ascii=False, allow_nan=False)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(payload + "\n")
    return emit


class BatchCost:
    """Measure one serial pipeline batch; callbacks integrate the runner's torch.

    A final exception is recorded and propagated. CUDA callbacks are optional;
    absent callbacks mean unmeasured GPU cost, not zero GPU cost. Stage boundaries
    synchronize when provided; profiling perturbation must be disclosed.
    """

    def __init__(self, *, run_id, config_id, batch_id, sample_ids, emit,
                 synchronize=None, reset_gpu_peak=None, memory_snapshot=None,
                 metadata=None, clock=time.perf_counter):
        if not sample_ids or len(sample_ids) != len(set(sample_ids)):
            raise ValueError("A batch requires nonempty, unique sample IDs")
        self.emit, self.synchronize = emit, synchronize
        self.reset_gpu_peak, self.memory_snapshot = reset_gpu_peak, memory_snapshot
        self.clock = clock
        self.record = dict(schema_version="verifier-cost-v1", run_id=run_id,
            config_id=config_id, batch_id=batch_id, sample_ids=list(sample_ids),
            attempted_count=len(sample_ids), sample_statuses=None,
            batch_status=None, exception_type=None, batch_elapsed_s=None,
            amortized_s_per_attempt=None, amortized_s_per_success=None,
            timing_mode="cuda_synchronized_wall" if synchronize else "wall_without_cuda_sync",
            measurement_errors=[], stages=[], counters=dict.fromkeys(COUNTERS),
            memory_start=None, memory_end=None, metadata=metadata or {})
        self.active_stage = None
        self.entered = False
        self.closed = False

    def _sync(self):
        if self.synchronize:
            self.synchronize()

    def _finish_sync(self, scope):
        try:
            self._sync()
        except Exception as error:
            self.record["measurement_errors"].append(dict(scope=scope, operation="synchronize",
                                                         exception_type=type(error).__name__))

    def _memory(self, scope):
        if not self.memory_snapshot:
            return None
        try:
            return self.memory_snapshot()
        except Exception as error:
            self.record["measurement_errors"].append(dict(scope=scope, operation="memory_snapshot",
                                                         exception_type=type(error).__name__))
            return None

    def __enter__(self):
        if self.entered:
            raise RuntimeError("BatchCost cannot be reused")
        self._sync()
        if self.reset_gpu_peak:
            self.reset_gpu_peak()
        self.record["memory_start"] = self._memory("batch_start")
        self.record["started_at_utc"] = datetime.now(timezone.utc).isoformat()
        self.start = self.clock()
        self.entered = True
        return self

    def _check_active(self):
        if not self.entered or self.closed:
            raise RuntimeError("Operation requires an active batch context")

    def add_counts(self, **counts):
        self._check_active()
        for name, value in counts.items():
            if name not in COUNTERS or type(value) is not int or value < 0:
                raise ValueError(f"Invalid workload count: {name}")
        for name, value in counts.items():
            current = self.record["counters"][name]
            self.record["counters"][name] = (current or 0) + value

    def set_sample_statuses(self, statuses):
        self._check_active()
        allowed = {"ok", "error", "oom", "timeout", "skipped"}
        if set(statuses) != set(self.record["sample_ids"]) or not set(statuses.values()) <= allowed:
            raise ValueError("Statuses must cover exactly this batch's sample IDs")
        self.record["sample_statuses"] = dict(statuses)

    @contextmanager
    def stage(self, name):
        self._check_active()
        if self.active_stage is not None:
            raise RuntimeError("Nested/overlapping stages are not additive; use serial stages")
        self._sync()
        start = self.clock()
        self.active_stage = name
        failure = None
        try:
            yield
        except BaseException as error:
            failure = type(error).__name__
            raise
        finally:
            self._finish_sync(name)
            self.record["stages"].append(dict(name=name, elapsed_s=self.clock()-start,
                                              exception_type=failure))
            self.active_stage = None

    def __exit__(self, exc_type, exc, traceback):
        self._finish_sync("batch_end")
        elapsed = self.clock() - self.start
        self.closed = True
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid elapsed time")
        self.record["batch_elapsed_s"] = elapsed
        self.record["amortized_s_per_attempt"] = elapsed / self.record["attempted_count"]
        self.record["memory_end"] = self._memory("batch_end")
        self.record["exception_type"] = exc_type.__name__ if exc_type else None
        statuses = self.record["sample_statuses"]
        if statuses is not None:
            successes = sum(status == "ok" for status in statuses.values())
            self.record["succeeded_count"] = successes
            # Conditional on successes; total cost still includes failed attempts.
            if successes:
                self.record["amortized_s_per_success"] = elapsed / successes
        else:
            self.record["succeeded_count"] = None
        self.record["batch_status"] = "error" if exc_type else (
            "ok" if statuses is not None and all(v == "ok" for v in statuses.values()) else "partial_or_unknown")
        self.record["measurement_valid"] = not self.record["measurement_errors"]
        try:
            self.emit(self.record)
        except Exception as logging_error:
            if exc is None:
                raise
            if hasattr(exc, "add_note"):
                exc.add_note(f"Cost record emission also failed: {type(logging_error).__name__}")
        return False
