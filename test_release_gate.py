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

    def test_access_policy_blocks_lower_rank_leak_without_metric_drop(self):
        root = Path(__file__).resolve().parent
        fixture = root / "fixtures" / "access-policy.json"
        baseline = root / "examples" / "access-baseline.json"
        candidate = root / "examples" / "access-candidate.json"
        args = ["--fixture", str(fixture), "--k", "1", "--max-drop", "1",
                "--baseline", str(baseline)]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            with redirect_stdout(io.StringIO()) as markdown:
                self.assertEqual(gate.main(args + ["--candidate", str(candidate),
                                                   "--json", str(output)]), 1)
            report = json.loads(output.read_text())
            self.assertFalse(report["passed"])
            self.assertEqual(report["failures"], ["access_policy"])
            self.assertTrue(all(value == 0 for value in report["deltas"].values()))
            self.assertEqual(report["baseline"]["access_violations"], {})
            self.assertEqual(report["candidate"]["access_violations"],
                             {"a-billing": {"ranked": ["tenant-b"], "citations": []}})
            self.assertIn("unauthorized ranking IDs", markdown.getvalue())
            with redirect_stdout(io.StringIO()):
                self.assertEqual(gate.main(args + ["--candidate", str(baseline)]), 0)
                # An unchanged leaking run must still block, but a fixed
                # candidate may ship against a previously leaking baseline.
                leaking = args[:-1] + [str(candidate)]
                self.assertEqual(gate.main(leaking + ["--candidate", str(candidate)]), 1)
                self.assertEqual(gate.main(leaking + ["--candidate", str(baseline)]), 0)

    def test_access_policy_checks_citations_even_when_not_retrieved(self):
        fixture = json.loads((gate.DEFAULT_FIXTURE.parent / "access-policy.json").read_text())
        rows = gate.fixture_run(fixture, 3, "baseline")
        self.assertEqual(gate.score(fixture, rows, 3)["access_violations"], {})
        rows["a-billing"]["citations"].append("tenant-b")
        rows["a-unknown"]["citations"].append("not-in-fixture")
        report = gate.score(fixture, rows, 3)["access_violations"]
        self.assertEqual(report["a-billing"], {"ranked": [], "citations": ["tenant-b"]})
        self.assertEqual(report["a-unknown"], {"ranked": [], "citations": ["not-in-fixture"]})

    def test_access_policy_rejects_incomplete_or_inconsistent_allowlists(self):
        path = gate.DEFAULT_FIXTURE.parent / "access-policy.json"
        for scope, expected in (
            (None, "every query"),
            (["public-help"], "relevance labels"),
            (["tenant-a", "missing"], "unknown document"),
            (["tenant-a", "tenant-a"], "duplicate"),
            ("tenant-a", "list of IDs"),
        ):
            with self.subTest(scope=scope):
                fixture = json.loads(path.read_text())
                fixture["queries"][0]["allowed_docs"] = scope
                with self.assertRaisesRegex(ValueError, expected):
                    gate.access_policy(fixture)
        # Empty allowlist on an unanswerable query is valid and must not
        # accidentally be treated as unrestricted.
        fixture = json.loads(path.read_text())
        fixture["queries"][1]["allowed_docs"] = []
        rows = gate.fixture_run(fixture, 3, "baseline")
        self.assertEqual(gate.score(fixture, rows, 3)["access_violations"], {})
        rows["a-unknown"]["ranked"] = ["public-help"]
        self.assertEqual(gate.score(fixture, rows, 3)["access_violations"],
                         {"a-unknown": {"ranked": ["public-help"], "citations": []}})

    def test_audit_explains_q4_regression_and_preserves_release_semantics(self):
        root = Path(__file__).resolve().parent
        args = ["--k", "3", "--baseline", str(root / "examples/baseline.json"),
                "--candidate", str(root / "examples/candidate.json")]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(gate.main(args + ["--json", str(path)]), 1)
                default = json.loads(path.read_text())
            with redirect_stdout(io.StringIO()) as markdown:
                self.assertEqual(gate.main(args + ["--audit", "--json", str(path)]), 1)
            audit = json.loads(path.read_text())
            self.assertNotIn("query_declines", default)
            self.assertEqual(audit["query_declines"], {
                "q4": ["rr", "citation_hit", "unsupported_citation_count"]
            })
            before = audit["baseline"]["queries"]["q4"]["evidence"]
            after = audit["candidate"]["queries"]["q4"]["evidence"]
            self.assertEqual(before["top_k"], ["export", "deletion"])
            self.assertEqual(after["top_k"], ["deletion", "export"])
            self.assertEqual(after["relevant_ids"], ["export"])
            self.assertEqual(after["missed_relevant_ids"], [])
            self.assertEqual(before["supported_citations"], ["export"])
            self.assertEqual(after["supported_citations"], [])
            self.assertEqual(after["unsupported_citations"],
                             [{"id": "deletion", "reason": "irrelevant_top_k"}])
            self.assertIn("q4: rr, citation_hit, unsupported_citation_count", markdown.getvalue())
            # No existing JSON key/value changes after the additive evidence
            # is removed (external runs omit timing and are deterministic).
            audit.pop("query_declines")
            for run in ("baseline", "candidate"):
                for query in audit[run]["queries"].values():
                    query.pop("evidence")
            self.assertEqual(audit, default)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(gate.main(args + ["--audit", "--max-drop", "1"]), 0)

    def test_audit_distinguishes_citation_failure_causes_and_missed_labels(self):
        rows = gate.fixture_run(self.data, 3, "baseline")
        rows["q4"] = {
            "ranked": ["deletion", "export"],
            "citations": ["missing", "billing", "export", "deletion"],
        }
        evidence = gate.score(self.data, rows, 1, audit=True)["queries"]["q4"]["evidence"]
        self.assertEqual(evidence["missed_relevant_ids"], ["export"])
        self.assertEqual(evidence["unsupported_citations"], [
            {"id": "missing", "reason": "unknown_document"},
            {"id": "billing", "reason": "not_retrieved"},
            {"id": "export", "reason": "below_top_k"},
            {"id": "deletion", "reason": "irrelevant_top_k"},
        ])
        self.assertEqual(evidence["supported_citations"], [])

    def test_audit_clean_and_access_policy_reports(self):
        root = Path(__file__).resolve().parent
        fixture = root / "fixtures/access-policy.json"
        baseline = root / "examples/access-baseline.json"
        candidate = root / "examples/access-candidate.json"
        args = ["--fixture", str(fixture), "--k", "1", "--max-drop", "1",
                "--baseline", str(baseline), "--audit"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(gate.main(args + ["--candidate", str(baseline),
                                                   "--json", str(path)]), 0)
                clean = json.loads(path.read_text())
                self.assertEqual(clean["query_declines"], {})
                self.assertEqual(gate.main(args + ["--candidate", str(candidate),
                                                   "--json", str(path)]), 1)
            report = json.loads(path.read_text())
            self.assertEqual(report["query_declines"], {})
            self.assertEqual(report["failures"], ["access_policy"])
            self.assertEqual(report["candidate"]["queries"]["a-billing"]["evidence"]
                             ["access_violations"], {
                                 "ranked": ["tenant-b"], "citations": []
                             })
            # Report is ID-only, not fixture question/document content.
            raw = path.read_text()
            self.assertNotIn("Tenant A account billing policy", raw)
            self.assertNotIn("Neptune orbital period", raw)

    def test_missing_fixture_returns_input_error(self):
        with redirect_stderr(io.StringIO()):
            self.assertEqual(gate.main(["--fixture", "nonexistent-file.json"]), 2)


if __name__ == "__main__":
    unittest.main()
