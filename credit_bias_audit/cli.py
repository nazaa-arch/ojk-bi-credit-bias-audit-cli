"""CLI entry point for OJK/BI Credit-Scoring Bias Audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from .metrics import load_records, run_bias_audit
from .report import render_json_report, render_markdown_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="credit-bias-audit",
        description="Zero-dependency AI Credit-Scoring & Bias Audit CLI (OJK/BI Ready).",
    )
    parser.add_argument("--input", required=True, help="Path to CSV or JSON credit predictions file")
    parser.add_argument("--group-col", required=True, help="Protected demographic group column")
    parser.add_argument("--pred-col", required=True, help="Model approval prediction column (0/1)")
    parser.add_argument("--label-col", default=None, help="Optional ground-truth repayment label column")
    parser.add_argument("--reference-group", default=None, help="Optional reference group name")
    parser.add_argument(
        "--format",
        choices=["json", "markdown"],
        default="markdown",
        help="Report output format",
    )
    parser.add_argument("--output", default=None, help="Optional file path to write report")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    records = load_records(args.input)
    result = run_bias_audit(
        records=records,
        group_col=args.group_col,
        pred_col=args.pred_col,
        label_col=args.label_col,
        reference_group=args.reference_group,
    )
    rendered = render_json_report(result) if args.format == "json" else render_markdown_report(result)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
