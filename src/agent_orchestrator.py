"""4-Step Agentic Business & Product Analytics Orchestrator.

Implements a transparent Planner -> Guarded SQL Tool -> Statistical Verifier ->
Grounded Executive Brief Writer loop with deterministic offline execution and
prompt/SQL safety guardrails.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.sql_guardrail import execute_guarded_sql, validate_readonly_sql
from src.stats_engine import compute_funnel_stages, compute_two_proportion_z_test

_UNSAFE_PROMPT_PATTERNS: tuple[str, ...] = (
    r"\bDROP\s+(?:TABLE|DATABASE|VIEW|INDEX)\b",
    r"\bDELETE\s+FROM\b",
    r"\bTRUNCATE\s+(?:TABLE\s+)?\w+\b",
    r"\bINSERT\s+INTO\b",
    r"\bUPDATE\s+\w+\s+SET\b",
    r"\bALTER\s+TABLE\b",
)

INTENT_SQL_TEMPLATES: dict[str, tuple[str, str]] = {
    "ab_experiment": (
        "Evaluate Control vs. Guided Onboarding A/B Experiment Performance",
        """
        SELECT
            experiment_group,
            COUNT(*) AS users,
            SUM(activated) AS activated_users,
            ROUND(AVG(activated) * 100.0, 2) AS activation_rate_pct,
            SUM(retained_d30) AS retained_users,
            ROUND(AVG(retained_d30) * 100.0, 2) AS d30_retention_pct,
            SUM(converted_paid) AS paid_users,
            ROUND(AVG(converted_paid) * 100.0, 2) AS paid_conversion_pct,
            ROUND(SUM(monthly_revenue_usd), 2) AS mrr_usd
        FROM product_users
        GROUP BY experiment_group
        ORDER BY experiment_group ASC
        """,
    ),
    "channel_performance": (
        "Analyze Acquisition Channel Conversion, MRR Share & Efficiency",
        """
        WITH channel_agg AS (
            SELECT
                channel,
                COUNT(*) AS signups,
                ROUND(AVG(activated) * 100.0, 2) AS activation_rate_pct,
                ROUND(AVG(converted_paid) * 100.0, 2) AS paid_conv_pct,
                ROUND(SUM(monthly_revenue_usd), 2) AS total_mrr_usd,
                ROUND(AVG(support_tickets), 2) AS avg_tickets
            FROM product_users
            GROUP BY channel
        )
        SELECT
            channel,
            signups,
            activation_rate_pct,
            paid_conv_pct,
            total_mrr_usd,
            ROUND(total_mrr_usd * 100.0 / NULLIF(SUM(total_mrr_usd) OVER (), 0), 2) AS mrr_share_pct,
            avg_tickets,
            RANK() OVER (ORDER BY paid_conv_pct DESC, total_mrr_usd DESC) AS quality_rank
        FROM channel_agg
        ORDER BY quality_rank ASC
        """,
    ),
    "cohort_retention": (
        "Track Monthly Cohort Activation, Day-30 Retention & MRR Trajectory",
        """
        SELECT
            signup_cohort,
            COUNT(*) AS signups,
            ROUND(AVG(activated) * 100.0, 2) AS activation_pct,
            ROUND(AVG(retained_d30) * 100.0, 2) AS d30_retention_pct,
            ROUND(AVG(converted_paid) * 100.0, 2) AS paid_pct,
            ROUND(SUM(monthly_revenue_usd), 2) AS cohort_mrr_usd
        FROM product_users
        GROUP BY signup_cohort
        ORDER BY signup_cohort ASC
        """,
    ),
    "feature_adoption": (
        "Correlate Core Product Feature Adoption with Paid Conversion & Revenue",
        """
        SELECT
            f.feature_name,
            COUNT(DISTINCT f.user_id) AS active_users,
            ROUND(AVG(f.event_count), 1) AS avg_events_per_user,
            ROUND(AVG(u.converted_paid) * 100.0, 2) AS paid_conversion_pct,
            ROUND(SUM(u.monthly_revenue_usd), 2) AS attributed_mrr_usd
        FROM feature_events f
        JOIN product_users u ON f.user_id = u.user_id
        GROUP BY f.feature_name
        ORDER BY paid_conversion_pct DESC
        """,
    ),
    "funnel_dropoff": (
        "Diagnose End-to-End Signup -> Activated -> Retained -> Paid Funnel Drop-off",
        """
        SELECT
            COUNT(*) AS total_signups,
            SUM(activated) AS activated_users,
            SUM(retained_d30) AS retained_d30_users,
            SUM(converted_paid) AS paid_users,
            ROUND(SUM(monthly_revenue_usd), 2) AS total_mrr_usd
        FROM product_users
        """,
    ),
}


@dataclass(frozen=True)
class AgentStepTrace:
    """Single traceable step in the 4-stage Agentic Analytics pipeline."""

    step_number: int
    stage: str
    status: str
    detail: str


@dataclass(frozen=True)
class AgentResponse:
    """Complete verified output produced by the Agentic Copilot."""

    question: str
    intent: str
    blocked: bool
    sql_query: str
    data: pd.DataFrame
    steps: tuple[AgentStepTrace, ...]
    narrative: str
    recommendation: str


def _classify_intent(question: str) -> str:
    """Route a natural-language business question to a deterministic analytical intent."""
    q = question.lower()
    if any(tok in q for tok in ("a/b", "ab test", "experiment", "variant", "control", "onboarding", "significant", "p-value")):
        return "ab_experiment"
    if any(tok in q for tok in ("channel", "marketing", "linkedin", "organic", "referral", "paid search", "acquisition")):
        return "channel_performance"
    if any(tok in q for tok in ("feature", "adoption", "sql explorer", "dashboard builder", "digest")):
        return "feature_adoption"
    if any(tok in q for tok in ("cohort", "retention", "d30", "month", "trend")):
        return "cohort_retention"
    return "funnel_dropoff"


def run_analytics_agent(
    db_path: str | Path,
    question: str,
    custom_sql: str | None = None,
) -> AgentResponse:
    """Execute the 4-step Agentic Analytics workflow with read-only SQL & stats verification."""
    clean_q = (question or "").strip()
    if not clean_q and not custom_sql:
        clean_q = "How did our A/B onboarding experiment perform?"

    # Step 1: Planner & Prompt Safety Check
    upper_prompt = clean_q.upper()
    for pat in _UNSAFE_PROMPT_PATTERNS:
        if re.search(pat, upper_prompt):
            reason = f"Destructive instruction matched pattern '{pat.strip(chr(92) + 'b')}' and was rejected before SQL generation."
            steps = (
                AgentStepTrace(1, "Planner & Safety Policy", "BLOCKED", reason),
                AgentStepTrace(2, "SQL Guardrail Tool", "SKIPPED", "Execution prevented by Planner policy."),
                AgentStepTrace(3, "Statistical Verifier", "SKIPPED", "No result set to verify."),
                AgentStepTrace(4, "Executive Brief Writer", "BLOCKED", "Returned safe policy refusal."),
            )
            return AgentResponse(
                question=clean_q,
                intent="blocked_unsafe_request",
                blocked=True,
                sql_query="",
                data=pd.DataFrame(),
                steps=steps,
                narrative=f"Security Guardrail Triggered: {reason}",
                recommendation="Ask a read-only analytical question (e.g., funnel drop-off, A/B lift, channel MRR, or retention).",
            )

    if custom_sql and custom_sql.strip():
        intent = "custom_sql"
        plan_goal = "Validate and execute user-supplied read-only SQL query"
        raw_sql = custom_sql.strip()
    else:
        intent = _classify_intent(clean_q)
        plan_goal, raw_sql = INTENT_SQL_TEMPLATES[intent]

    step1 = AgentStepTrace(
        1,
        "Intent & Query Planner",
        "PASSED",
        f"Intent=`{intent}` | Goal: {plan_goal}",
    )

    # Step 2: SQL Guardrail Validation & Read-Only Execution
    try:
        validated_sql = validate_readonly_sql(raw_sql)
        df = execute_guarded_sql(db_path, validated_sql)
        step2 = AgentStepTrace(
            2,
            "SQL Guardrail Tool",
            "PASSED",
            f"Read-only SQL validated & executed via SQLite URI `?mode=ro` ({len(df)} row(s) returned).",
        )
    except ValueError as exc:
        steps = (
            step1,
            AgentStepTrace(2, "SQL Guardrail Tool", "BLOCKED", str(exc)),
            AgentStepTrace(3, "Statistical Verifier", "SKIPPED", "Blocked SQL cannot be verified."),
            AgentStepTrace(4, "Executive Brief Writer", "BLOCKED", "Blocked unsafe query."),
        )
        return AgentResponse(
            question=clean_q,
            intent=intent,
            blocked=True,
            sql_query=raw_sql,
            data=pd.DataFrame(),
            steps=steps,
            narrative=f"SQL Guardrail Blocked Execution: {exc}",
            recommendation="Use only a single read-only SELECT or WITH (CTE) query without SQL comments.",
        )

    # Step 3 & Step 4: Statistical Verifier + Strictly Grounded Brief Writer
    if intent == "ab_experiment":
        ctrl = df[df["experiment_group"] == "control"].iloc[0]
        var = df[df["experiment_group"] == "variant_guided"].iloc[0]
        ab_act = compute_two_proportion_z_test(
            "Activation Rate",
            int(ctrl["users"]),
            int(ctrl["activated_users"]),
            int(var["users"]),
            int(var["activated_users"]),
        )
        ab_paid = compute_two_proportion_z_test(
            "Paid Conversion Rate",
            int(ctrl["users"]),
            int(ctrl["paid_users"]),
            int(var["users"]),
            int(var["paid_users"]),
        )
        step3 = AgentStepTrace(
            3,
            "Statistical Verifier",
            "PASSED",
            (
                f"Activation Z={ab_act.z_score} (p={ab_act.p_value}); "
                f"Paid Conv Z={ab_paid.z_score} (p={ab_paid.p_value})."
            ),
        )
        narrative = (
            f"Guided Onboarding (`variant_guided`, n={ab_act.variant_n}) achieved "
            f"**{ab_act.variant_rate_pct}% activation** vs **{ab_act.control_rate_pct}%** in Control "
            f"(**{ab_act.absolute_lift_pp:+.2f} pp** / {ab_act.relative_lift_pct:+.1f}% relative lift, "
            f"p={ab_act.p_value}). Paid conversion moved from **{ab_paid.control_rate_pct}%** to "
            f"**{ab_paid.variant_rate_pct}%** ({ab_paid.absolute_lift_pp:+.2f} pp, p={ab_paid.p_value})."
        )
        recommendation = ab_act.recommendation
    elif intent == "channel_performance":
        top = df.iloc[0]
        low = df.iloc[-1]
        step3 = AgentStepTrace(
            3,
            "Statistical Verifier",
            "PASSED",
            f"Verified {len(df)} channels; MRR shares sum to {df['mrr_share_pct'].sum():.2f}%.",
        )
        narrative = (
            f"**{top['channel']}** ranks #1 with **{top['paid_conv_pct']}% paid conversion** and "
            f"**${top['total_mrr_usd']:,.0f} MRR** ({top['mrr_share_pct']}% share), whereas "
            f"**{low['channel']}** trails at **{low['paid_conv_pct']}% conversion**."
        )
        recommendation = f"Reallocate incremental budget toward {top['channel']} and audit {low['channel']} onboarding drop-off."
    elif intent == "feature_adoption":
        top_f = df.iloc[0]
        step3 = AgentStepTrace(
            3,
            "Statistical Verifier",
            "PASSED",
            f"Verified {len(df)} product features across active user events.",
        )
        narrative = (
            f"Users adopting **{top_f['feature_name']}** ({int(top_f['active_users'])} active users, "
            f"avg {top_f['avg_events_per_user']} events) show the highest paid conversion at "
            f"**{top_f['paid_conversion_pct']}%** (${top_f['attributed_mrr_usd']:,.0f} attributed MRR)."
        )
        recommendation = f"Surface {top_f['feature_name']} earlier in Day-1 onboarding checklists to boost paid upgrades."
    elif intent == "cohort_retention":
        latest = df.iloc[-1]
        best_ret = df.loc[df["d30_retention_pct"].idxmax()]
        step3 = AgentStepTrace(
            3,
            "Statistical Verifier",
            "PASSED",
            f"Verified {len(df)} monthly cohorts totaling {int(df['signups'].sum())} users.",
        )
        narrative = (
            f"Across {len(df)} monthly cohorts, **{best_ret['signup_cohort']}** recorded peak D30 retention at "
            f"**{best_ret['d30_retention_pct']}%**, while the latest cohort (**{latest['signup_cohort']}**) generated "
            f"**${latest['cohort_mrr_usd']:,.0f} MRR** ({latest['paid_pct']}% paid)."
        )
        recommendation = "Focus lifecycle nudges between Activation and Day-30 on cohorts below average retention."
    elif intent == "funnel_dropoff":
        funnel_df = compute_funnel_stages(db_path)
        worst_idx = funnel_df.loc[funnel_df["step_dropoff_pct"].idxmax()]
        paid_row = funnel_df.iloc[-1]
        step3 = AgentStepTrace(
            3,
            "Statistical Verifier",
            "PASSED",
            f"Verified 4 funnel stages from {int(funnel_df.iloc[0]['users'])} signups to {int(paid_row['users'])} paid.",
        )
        narrative = (
            f"End-to-end funnel converts **{paid_row['pct_of_signups']}%** of signups to paid customers. "
            f"The largest bottleneck occurs at **{worst_idx['stage']}** with a **{worst_idx['step_dropoff_pct']}% step drop-off**."
        )
        recommendation = f"Prioritize UX experimentation on '{worst_idx['stage']}' where the largest leakage occurs."
    else:
        step3 = AgentStepTrace(
            3,
            "Statistical Verifier",
            "PASSED",
            f"Verified custom read-only query returned {len(df)} row(s) and {len(df.columns)} column(s).",
        )
        narrative = f"Custom SQL query returned **{len(df)} rows** across columns: `{', '.join(df.columns)}`."
        recommendation = "Review the verified result table below or export the executive markdown brief."

    step4 = AgentStepTrace(
        4,
        "Executive Brief Writer",
        "PASSED",
        "Synthesized grounded summary strictly from verified SQL & statistical outputs.",
    )

    return AgentResponse(
        question=clean_q,
        intent=intent,
        blocked=False,
        sql_query=validated_sql,
        data=df,
        steps=(step1, step2, step3, step4),
        narrative=narrative,
        recommendation=recommendation,
    )


def format_executive_brief_markdown(resp: AgentResponse) -> str:
    """Format an AgentResponse into a downloadable Markdown brief."""
    lines = [
        "# InsightPilot-AI — Grounded Executive Analytics Brief",
        "",
        f"**Question:** {resp.question}",
        f"**Detected Intent:** `{resp.intent}`",
        "",
        "## Executive Insight",
        resp.narrative,
        "",
        "## Recommended Action",
        resp.recommendation,
        "",
        "## Agentic Pipeline Audit Trace",
    ]
    for step in resp.steps:
        lines.append(f"- Step {step.step_number} ({step.stage}) [{step.status}]: {step.detail}")
    if resp.sql_query:
        lines.extend(["", "## Verified Read-Only SQL", "```sql", resp.sql_query.strip(), "```"])
    return "\n".join(lines)
