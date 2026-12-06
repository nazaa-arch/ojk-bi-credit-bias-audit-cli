"""Unit tests for OJK/BI Credit-Scoring & Bias Audit CLI."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from credit_bias_audit.cli import main as cli_main
from credit_bias_audit.metrics import load_records, run_bias_audit
from credit_bias_audit.report import render_json_report, render_markdown_report


class TestCreditBiasAudit(unittest.TestCase):
    def test_fair_dataset_passes_ojk_bi_readiness(self) -> None:
        records = [
            {"group": "A", "income": 12, "score": 720, "label": 1, "pred": 1},
            {"group": "A", "income": 10, "score": 700, "label": 1, "pred": 1},
            {"group": "A", "income": 6, "score": 590, "label": 0, "pred": 0},
            {"group": "B", "income": 12, "score": 715, "label": 1, "pred": 1},
            {"group": "B", "income": 11, "score": 705, "label": 1, "pred": 1},
            {"group": "B", "income": 5, "score": 580, "label": 0, "pred": 0},
        ]
        res = run_bias_audit(records, group_col="group", pred_col="pred", label_col="label")
        self.assertEqual(res.ojk_bi_readiness, "PASS_READY_FOR_OJK_BI_REVIEW")
        self.assertAlmostEqual(res.min_disparate_impact_ratio, 1.0)
        self.assertAlmostEqual(res.demographic_parity_difference, 0.0)
        self.assertAlmostEqual(res.equal_opportunity_difference, 0.0)

    def test_biased_dataset_flags_disparate_impact_and_remediation(self) -> None:
        records = [
            {"region": "Java", "score": 720, "repaid": 1, "approved": 1},
            {"region": "Java", "score": 710, "repaid": 1, "approved": 1},
            {"region": "Java", "score": 700, "repaid": 1, "approved": 1},
            {"region": "Java", "score": 680, "repaid": 0, "approved": 1},
            {"region": "NonJava", "score": 720, "repaid": 1, "approved": 1},
            {"region": "NonJava", "score": 710, "repaid": 1, "approved": 0},
            {"region": "NonJava", "score": 700, "repaid": 1, "approved": 0},
            {"region": "NonJava", "score": 650, "repaid": 0, "approved": 0},
        ]
        res = run_bias_audit(records, group_col="region", pred_col="approved", label_col="repaid")
        self.assertEqual(res.ojk_bi_readiness, "FAIL_REMEDIATION_REQUIRED")
        self.assertLess(res.min_disparate_impact_ratio, 0.80)
        self.assertGreater(res.demographic_parity_difference, 0.20)
        self.assertGreater(res.equal_opportunity_difference, 0.50)

    def test_feature_attributions_rank_strongest_predictor(self) -> None:
        records = [
            {"grp": "X", "credit_score": 800, "noise": 1, "pred": 1},
            {"grp": "X", "credit_score": 780, "noise": 2, "pred": 1},
            {"grp": "Y", "credit_score": 520, "noise": 1, "pred": 0},
            {"grp": "Y", "credit_score": 500, "noise": 2, "pred": 0},
        ]
        res = run_bias_audit(records, group_col="grp", pred_col="pred")
        self.assertGreaterEqual(len(res.feature_attributions), 1)
        self.assertEqual(res.feature_attributions[0]["feature"], "credit_score")
        self.assertEqual(res.feature_attributions[0]["direction"], "positive")

    def test_json_and_markdown_reports(self) -> None:
        records = load_records("sample_data/credit_predictions.csv")
        res = run_bias_audit(
            records,
            group_col="region",
            pred_col="predicted_approved",
            label_col="actual_repaid",
        )
        md = render_markdown_report(res)
        self.assertIn("# OJK/BI AI Credit-Scoring Bias Audit Report", md)
        self.assertIn("Outside_Java", md)

        parsed = json.loads(render_json_report(res))
        self.assertEqual(parsed["total_records"], 10)
        self.assertEqual(parsed["protected_attribute"], "region")

    def test_cli_json_and_file_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "audit.json")
            rc = cli_main(
                [
                    "--input",
                    "sample_data/credit_predictions.csv",
                    "--group-col",
                    "region",
                    "--pred-col",
                    "predicted_approved",
                    "--label-col",
                    "actual_repaid",
                    "--format",
                    "json",
                    "--output",
                    out_path,
                ]
            )
            self.assertEqual(rc, 0)
            with open(out_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertIn("ojk_bi_readiness", data)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc2 = cli_main(
                    [
                        "--input",
                        "sample_data/credit_predictions.csv",
                        "--group-col",
                        "region",
                        "--pred-col",
                        "predicted_approved",
                        "--format",
                        "markdown",
                    ]
                )
            self.assertEqual(rc2, 0)
            self.assertIn("Disparate Impact Ratio", buf.getvalue())

    def test_empty_dataset_raises(self) -> None:
        with self.assertRaises(ValueError):
            run_bias_audit([], group_col="region", pred_col="approved")


if __name__ == "__main__":
    unittest.main()
