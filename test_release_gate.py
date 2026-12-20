import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

import release_gate as gate


class ReleaseGateTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(gate.DEFAULT_FIXTURE.read_text())

    def test_baseline_quality(self):
        report = gate.score(self.data, gate.fixture_run(self.data, 2, "baseline"), 2)
        self.assertEqual(report["metrics"]["recall_at_k"], 1.0)
        self.assertEqual(report["metrics"]["mrr_at_k"], 1.0)
        self.assertEqual(report["metrics"]["citation_precision"], 1.0)
        self.assertEqual(report["metrics"]["abstention_rate"], 1.0)
        self.assertIsNotNone(report["p95_ms"])

    def test_unsupported_citation_not_credited(self):
        rows = gate.fixture_run(self.data, 2, "baseline")
        rows["q1"]["citations"] = ["missing"]
        metrics = gate.score(self.data, rows, 2)["metrics"]
        self.assertAlmostEqual(metrics["citation_precision"], 0.8)
        self.assertAlmostEqual(metrics["citation_coverage"], 0.8)

    def test_zero_citations_cannot_game_metrics(self):
        rows = gate.fixture_run(self.data, 2, "baseline")
        for row in rows.values():
            row["citations"] = []
        metrics = gate.score(self.data, rows, 2)["metrics"]
        self.assertEqual(metrics["citation_precision"], 0.0)
        self.assertEqual(metrics["citation_coverage"], 0.0)

    def test_duplicate_ranked_documents_rejected(self):
        rows = gate.fixture_run(self.data, 2, "baseline")
        rows["q1"]["ranked"] = ["account", "account"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            gate.score(self.data, rows, 2)

    def test_cli_healthy_and_regressed(self):
        for args, expected in (([], 0), (["--demo-regression"], 1)):
            with self.subTest(args=args), redirect_stdout(io.StringIO()) as report:
                self.assertEqual(gate.main(args), expected)
                self.assertIn("PASS" if expected == 0 else "FAIL", report.getvalue())

    def test_cli_compares_complete_external_runs(self):
        examples = Path(__file__).resolve().parent / "examples"
        baseline = examples / "baseline.json"
        candidate = examples / "candidate.json"
        args = ["--k", "3", "--baseline", str(baseline)]
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "report.json"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(gate.main(args + ["--candidate", str(baseline)]), 0)
                self.assertEqual(
                    gate.main(args + ["--candidate", str(candidate), "--json", str(report_path)]),
                    1,
                )

            report = json.loads(report_path.read_text())
            original = report["baseline"]["metrics"]
            changed = report["candidate"]["metrics"]
            for name, before, after in (
                ("recall_at_k", 1.0, 1.0),
                ("mrr_at_k", 1.0, 0.9),
                ("citation_precision", 1.0, 0.8),
                ("citation_coverage", 1.0, 0.8),
            ):
                with self.subTest(metric=name):
                    self.assertAlmostEqual(original[name], before)
                    self.assertAlmostEqual(changed[name], after)

            q4 = report["candidate"]["queries"]["q4"]
            self.assertEqual((q4["rr"], q4["citation_checks"]), (0.5, [0, 1]))

            incomplete = json.loads(candidate.read_text())
            del incomplete["q6"]
            incomplete_path = Path(directory) / "incomplete.json"
            incomplete_path.write_text(json.dumps(incomplete))
            with redirect_stderr(io.StringIO()) as error:
                self.assertEqual(gate.main(args + ["--candidate", str(incomplete_path)]), 2)
            self.assertIn("query IDs must match the fixture", error.getvalue())

    def test_missing_fixture_returns_input_error(self):
        with redirect_stderr(io.StringIO()):
            self.assertEqual(gate.main(["--fixture", "nonexistent-file.json"]), 2)


if __name__ == "__main__":
    unittest.main()
