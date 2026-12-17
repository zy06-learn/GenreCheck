import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("audit", Path(__file__).parents[1]/"scripts/audit_workload_coverage.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class CoverageTests(unittest.TestCase):
    def test_bin_edges_are_inclusive_on_upper_boundary(self):
        source = lambda n:audit.length_bin(n, (512,1024,2048,4096,8192), audit.SOURCE_BINS)
        self.assertEqual(source(512), "<=512")
        self.assertEqual(source(513), "512-1K")
        self.assertEqual(source(8192), "4-8K")
        self.assertEqual(source(8193), ">8K")
        summary = lambda n:audit.length_bin(n, (64,128,256), audit.SUMMARY_BINS)
        self.assertEqual(summary(64), "<=64")
        self.assertEqual(summary(65), "64-128")
        self.assertEqual(summary(256), "128-256")
        self.assertEqual(summary(257), ">256")

    def fixture(self):
        return [dict(faithful=i<20, source_group=str(i%10), generator="fixture") for i in range(40)]

    def test_minimum_gate_and_pooled_quality_restriction(self):
        rows = self.fixture()
        eligible = audit.cell(rows, dataset="fixture")
        self.assertTrue(eligible["quality_eligible"])
        self.assertEqual(eligible["source_groups"], 10)
        self.assertFalse(audit.cell(rows, dataset="ALL")["quality_eligible"])
        self.assertFalse(audit.cell(rows[:-1], dataset="fixture")["quality_eligible"])

    def test_many_summaries_do_not_create_independent_groups(self):
        rows = self.fixture()
        for row in rows:
            row["source_group"] = "one-source"
        result = audit.cell(rows, dataset="fixture")
        self.assertFalse(result["quality_eligible"])
        self.assertEqual(result["source_groups"], 1)


if __name__ == "__main__":
    unittest.main()
