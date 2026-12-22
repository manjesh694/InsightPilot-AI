"""Product Funnel & Two-Proportion A/B Experiment Statistical Engine."""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class ABTestResult:
    """Two-proportion Z-test statistical verification result for Control vs. Variant."""

    metric_name: str
    control_n: int
    control_conversions: int
    control_rate_pct: float
    variant_n: int
    variant_conversions: int
    variant_rate_pct: float
    absolute_lift_pp: float
    relative_lift_pct: float
    z_score: float
    p_value: float
    is_significant_95: bool
    recommendation: str


def compute_two_proportion_z_test(
    metric_name: str,
    control_n: int,
    control_conversions: int,
    variant_n: int,
    variant_conversions: int,
) -> ABTestResult:
    """Compute exact two-tailed Z-test p-value and lift for an A/B product experiment."""
    if control_n <= 0 or variant_n <= 0:
        raise ValueError("Sample sizes (control_n and variant_n) must be greater than zero.")
    if control_conversions < 0 or variant_conversions < 0:
        raise ValueError("Conversions cannot be negative.")
    if control_conversions > control_n or variant_conversions > variant_n:
        raise ValueError("Conversions cannot exceed sample size.")

    p1 = control_conversions / control_n
    p2 = variant_conversions / variant_n
    pooled_p = (control_conversions + variant_conversions) / (control_n + variant_n)
    se = math.sqrt(pooled_p * (1.0 - pooled_p) * ((1.0 / control_n) + (1.0 / variant_n)))

    if se == 0.0:
        z_score = 0.0
        p_value = 1.0
    else:
        z_score = (p2 - p1) / se
        p_value = math.erfc(abs(z_score) / math.sqrt(2.0))

    abs_lift_pp = round((p2 - p1) * 100.0, 2)
    rel_lift_pct = round(((p2 - p1) / p1) * 100.0, 2) if p1 > 0 else 0.0
    significant = p_value < 0.05

    if significant and abs_lift_pp > 0:
        recommendation = "Statistically Significant Positive Lift (p < 0.05) — Recommend Full Rollout."
    elif significant and abs_lift_pp < 0:
        recommendation = "Statistically Significant Regression (p < 0.05) — Keep Control & Revert Variant."
    else:
        recommendation = "Not Statistically Significant at 95% Confidence — Continue Collecting Experiment Samples."

    return ABTestResult(
        metric_name=metric_name,
        control_n=control_n,
        control_conversions=control_conversions,
        control_rate_pct=round(p1 * 100.0, 2),
        variant_n=variant_n,
        variant_conversions=variant_conversions,
        variant_rate_pct=round(p2 * 100.0, 2),
        absolute_lift_pp=abs_lift_pp,
        relative_lift_pct=rel_lift_pct,
        z_score=round(z_score, 3),
        p_value=round(p_value, 6),
        is_significant_95=significant,
        recommendation=recommendation,
    )


def compute_funnel_stages(db_path: str | Path, channel: str | None = None) -> pd.DataFrame:
    """Calculate step-by-step product conversion funnel and stage drop-off rates."""
    where_clause = ""
    params: tuple[str, ...] = ()
    if channel and channel != "All Channels":
        where_clause = "WHERE channel = ?"
        params = (channel,)

    sql = f"""
        SELECT
            SUM(signed_up) AS signed_up,
            SUM(activated) AS activated,
            SUM(retained_d30) AS retained_d30,
            SUM(converted_paid) AS converted_paid
        FROM product_users
        {where_clause};
    """
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(sql, params).fetchone()

    signed_up, activated, retained, paid = (int(x or 0) for x in row)
    stages = [
        ("1. Signed Up", signed_up),
        ("2. Activated (Aha! Moment)", activated),
        ("3. Retained Day 30", retained),
        ("4. Converted to Paid", paid),
    ]

    records: list[dict[str, object]] = []
    prev_users = signed_up
    for idx, (label, count) in enumerate(stages):
        pct_of_top = round((count / signed_up) * 100.0, 2) if signed_up > 0 else 0.0
        step_conv = round((count / prev_users) * 100.0, 2) if (idx > 0 and prev_users > 0) else 100.0
        drop_off = round(100.0 - step_conv, 2) if idx > 0 else 0.0
        records.append(
            {
                "stage": label,
                "users": count,
                "pct_of_signups": pct_of_top,
                "step_conversion_pct": step_conv,
                "step_dropoff_pct": drop_off,
            }
        )
        prev_users = count

    return pd.DataFrame(records)
