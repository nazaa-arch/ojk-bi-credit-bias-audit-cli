"""Report formatters (JSON and Markdown) for OJK/BI credit-scoring bias audits."""

from __future__ import annotations

import json

from .metrics import AuditResult


def render_json_report(result: AuditResult) -> str:
    return json.dumps(result.to_dict(), indent=2)


def render_markdown_report(result: AuditResult) -> str:
    lines = [
        "# OJK/BI AI Credit-Scoring Bias Audit Report",
        "",
        f"- **Readiness Status:** `{result.ojk_bi_readiness}`",
        f"- **Total Records Audited:** {result.total_records}",
        f"- **Protected Attribute:** `{result.protected_attribute}` (Reference: `{result.reference_group}`)",
        f"- **Overall Approval Rate:** {result.overall_approval_rate:.2%}",
        f"- **Min Disparate Impact Ratio (4/5ths Rule >= 0.80):** {result.min_disparate_impact_ratio:.4f}",
        f"- **Demographic Parity Difference:** {result.demographic_parity_difference:.4f}",
        f"- **Equal Opportunity Difference:** "
        + (
            f"{result.equal_opportunity_difference:.4f}"
            if result.equal_opportunity_difference is not None
            else "N/A"
        ),
        "",
        "## Group Breakdown",
        "",
        "| Group | Count | Approved | Approval Rate | TPR | DI Ratio | 4/5ths Rule |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for gm in result.group_metrics:
        tpr_str = f"{gm.true_positive_rate:.2%}" if gm.true_positive_rate is not None else "N/A"
        rule_str = "PASS" if gm.passes_four_fifths_rule else "FAIL"
        lines.append(
            f"| {gm.group} | {gm.count} | {gm.approved_count} | {gm.approval_rate:.2%} "
            f"| {tpr_str} | {gm.disparate_impact_ratio:.4f} | {rule_str} |"
        )

    lines.extend(["", "## Explainability: Top Feature Attributions", ""])
    if result.feature_attributions:
        lines.append("| Feature | Correlation with Approval | Abs Importance | Direction |")
        lines.append("|---|---:|---:|---|")
        for attr in result.feature_attributions[:10]:
            lines.append(
                f"| `{attr['feature']}` | {attr['correlation_with_approval']:+.4f} "
                f"| {attr['abs_importance']:.4f} | {attr['direction']} |"
            )
    else:
        lines.append("_No numeric features available for attribution analysis._")

    lines.extend(["", "## Audit Findings", ""])
    for finding in result.findings:
        lines.append(f"- {finding}")

    return "\n".join(lines) + "\n"
