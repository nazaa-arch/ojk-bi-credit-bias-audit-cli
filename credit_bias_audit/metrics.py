"""Core fairness, bias, and explainability metrics for tabular credit-scoring models."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class GroupMetrics:
    group: str
    count: int
    approved_count: int
    approval_rate: float
    true_positive_rate: Optional[float]
    disparate_impact_ratio: float
    passes_four_fifths_rule: bool


@dataclass
class AuditResult:
    total_records: int
    protected_attribute: str
    reference_group: str
    overall_approval_rate: float
    demographic_parity_difference: float
    equal_opportunity_difference: Optional[float]
    min_disparate_impact_ratio: float
    ojk_bi_readiness: str
    findings: List[str]
    group_metrics: List[GroupMetrics]
    feature_attributions: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_records": self.total_records,
            "protected_attribute": self.protected_attribute,
            "reference_group": self.reference_group,
            "overall_approval_rate": round(self.overall_approval_rate, 4),
            "demographic_parity_difference": round(self.demographic_parity_difference, 4),
            "equal_opportunity_difference": (
                round(self.equal_opportunity_difference, 4)
                if self.equal_opportunity_difference is not None
                else None
            ),
            "min_disparate_impact_ratio": round(self.min_disparate_impact_ratio, 4),
            "ojk_bi_readiness": self.ojk_bi_readiness,
            "findings": self.findings,
            "group_metrics": [asdict(g) for g in self.group_metrics],
            "feature_attributions": self.feature_attributions,
        }


def load_records(path: str | Path) -> List[Dict[str, Any]]:
    file_path = Path(path)
    if file_path.suffix.lower() == ".json":
        data = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("JSON input must be a list of record objects.")
        return data
    with file_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _to_binary(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    s = str(value).strip().lower()
    if s in {"1", "true", "yes", "approved", "approve"}:
        return 1
    if s in {"0", "false", "no", "rejected", "reject", "denied"}:
        return 0
    return 1 if float(s) >= 0.5 else 0


def _try_float(value: Any) -> Optional[float]:
    try:
        v = float(value)
        return None if math.isnan(v) or math.isinf(v) else v
    except (TypeError, ValueError):
        return None


def _pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def compute_feature_attributions(
    records: Sequence[Dict[str, Any]],
    pred_col: str,
    exclude_cols: Sequence[str],
) -> List[Dict[str, Any]]:
    """Compute zero-dependency correlation-based feature attribution summary."""
    if not records:
        return []
    preds = [float(_to_binary(r[pred_col])) for r in records]
    excluded = set(exclude_cols) | {pred_col}
    candidate_cols = [k for k in records[0].keys() if k not in excluded]
    attributions: List[Dict[str, Any]] = []
    for col in candidate_cols:
        pairs = []
        for rec, p in zip(records, preds):
            val = _try_float(rec.get(col))
            if val is not None:
                pairs.append((val, p))
        if len(pairs) < 2:
            continue
        corr = _pearson_corr([x for x, _ in pairs], [y for _, y in pairs])
        attributions.append(
            {
                "feature": col,
                "correlation_with_approval": round(corr, 4),
                "abs_importance": round(abs(corr), 4),
                "direction": "positive" if corr >= 0 else "negative",
            }
        )
    attributions.sort(key=lambda item: item["abs_importance"], reverse=True)
    return attributions


def run_bias_audit(
    records: Sequence[Dict[str, Any]],
    group_col: str,
    pred_col: str,
    label_col: Optional[str] = None,
    reference_group: Optional[str] = None,
    four_fifths_threshold: float = 0.80,
) -> AuditResult:
    if not records:
        raise ValueError("Dataset cannot be empty.")

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in records:
        if group_col not in row or pred_col not in row:
            raise KeyError(f"Missing required column '{group_col}' or '{pred_col}'.")
        grouped[str(row[group_col])].append(row)

    approval_rates: Dict[str, float] = {}
    tprs: Dict[str, Optional[float]] = {}
    approved_counts: Dict[str, int] = {}

    for grp, rows in grouped.items():
        preds = [_to_binary(r[pred_col]) for r in rows]
        approved = sum(preds)
        approved_counts[grp] = approved
        approval_rates[grp] = approved / len(rows)

        if label_col and label_col in rows[0]:
            pos_rows = [r for r in rows if _to_binary(r[label_col]) == 1]
            if pos_rows:
                tp = sum(_to_binary(r[pred_col]) for r in pos_rows)
                tprs[grp] = tp / len(pos_rows)
            else:
                tprs[grp] = None
        else:
            tprs[grp] = None

    if reference_group is None:
        reference_group = max(approval_rates.items(), key=lambda kv: kv[1])[0]
    elif reference_group not in approval_rates:
        raise ValueError(f"Reference group '{reference_group}' not found in '{group_col}'.")

    ref_rate = approval_rates[reference_group]
    group_metrics: List[GroupMetrics] = []
    for grp in sorted(grouped.keys()):
        rate = approval_rates[grp]
        di_ratio = (rate / ref_rate) if ref_rate > 0 else 1.0
        group_metrics.append(
            GroupMetrics(
                group=grp,
                count=len(grouped[grp]),
                approved_count=approved_counts[grp],
                approval_rate=round(rate, 4),
                true_positive_rate=round(tprs[grp], 4) if tprs[grp] is not None else None,
                disparate_impact_ratio=round(di_ratio, 4),
                passes_four_fifths_rule=di_ratio >= four_fifths_threshold,
            )
        )

    rates = list(approval_rates.values())
    dp_diff = max(rates) - min(rates)
    valid_tprs = [v for v in tprs.values() if v is not None]
    eo_diff = (max(valid_tprs) - min(valid_tprs)) if len(valid_tprs) >= 2 else None
    min_di = min(gm.disparate_impact_ratio for gm in group_metrics)
    overall_approved = sum(approved_counts.values()) / len(records)

    findings: List[str] = []
    if min_di < four_fifths_threshold:
        findings.append(
            f"Disparate Impact breach: minimum ratio {min_di:.2f} is below the 0.80 (4/5ths) threshold."
        )
    if dp_diff > 0.10:
        findings.append(
            f"Demographic Parity Difference ({dp_diff:.2f}) exceeds 0.10 governance tolerance."
        )
    if eo_diff is not None and eo_diff > 0.10:
        findings.append(
            f"Equal Opportunity Difference ({eo_diff:.2f}) exceeds 0.10 tolerance across qualified applicants."
        )

    if not findings:
        readiness = "PASS_READY_FOR_OJK_BI_REVIEW"
        findings.append("All fairness thresholds (4/5ths rule, DP diff, EO diff) are within tolerance.")
    elif min_di < 0.70 or dp_diff > 0.20:
        readiness = "FAIL_REMEDIATION_REQUIRED"
    else:
        readiness = "CONDITIONAL_REVIEW_REQUIRED"

    exclude = [group_col] + ([label_col] if label_col else [])
    attributions = compute_feature_attributions(records, pred_col=pred_col, exclude_cols=exclude)

    return AuditResult(
        total_records=len(records),
        protected_attribute=group_col,
        reference_group=reference_group,
        overall_approval_rate=overall_approved,
        demographic_parity_difference=dp_diff,
        equal_opportunity_difference=eo_diff,
        min_disparate_impact_ratio=min_di,
        ojk_bi_readiness=readiness,
        findings=findings,
        group_metrics=group_metrics,
        feature_attributions=attributions,
    )
