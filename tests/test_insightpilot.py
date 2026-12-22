"""Automated unit, guardrail, agentic workflow, and UI tests for InsightPilot-AI."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from src.agent_orchestrator import format_executive_brief_markdown, run_analytics_agent
from src.data_seed import init_product_database
from src.sql_guardrail import execute_guarded_sql, validate_readonly_sql
from src.stats_engine import compute_funnel_stages, compute_two_proportion_z_test

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_seed_database_and_funnel_math(tmp_path: Path) -> None:
    db_file = init_product_database(tmp_path / "insightpilot.db")
    assert db_file.exists()

    with sqlite3.connect(db_file) as conn:
        user_cnt = conn.execute("SELECT COUNT(*) FROM product_users").fetchone()[0]
        feat_cnt = conn.execute("SELECT COUNT(*) FROM feature_events").fetchone()[0]

    assert user_cnt == 600
    assert feat_cnt > 0

    funnel = compute_funnel_stages(db_file)
    assert len(funnel) == 4
    assert int(funnel.iloc[0]["users"]) == 600
    assert funnel.iloc[0]["users"] >= funnel.iloc[1]["users"] >= funnel.iloc[3]["users"]


def test_two_proportion_z_test_statistics() -> None:
    sig = compute_two_proportion_z_test("Activation", 500, 250, 500, 320)
    assert sig.absolute_lift_pp == 14.0
    assert sig.is_significant_95 is True
    assert sig.p_value < 0.05
    assert "Full Rollout" in sig.recommendation

    insig = compute_two_proportion_z_test("Activation", 100, 50, 100, 52)
    assert insig.is_significant_95 is False
    assert insig.p_value >= 0.05


def test_sql_guardrail_blocks_writes_and_allows_select(tmp_path: Path) -> None:
    db_file = init_product_database(tmp_path / "insightpilot.db")

    for bad_sql in (
        "DROP TABLE product_users",
        "DELETE FROM product_users WHERE 1=1",
        "SELECT * FROM product_users; DROP TABLE product_users;",
        "SELECT * FROM product_users -- comment",
        "UPDATE product_users SET monthly_revenue_usd = 0",
    ):
        with pytest.raises(ValueError):
            validate_readonly_sql(bad_sql)

    df = execute_guarded_sql(
        db_file,
        "WITH cte AS (SELECT channel, COUNT(*) AS cnt FROM product_users GROUP BY channel) SELECT * FROM cte",
    )
    assert len(df) == 4
    assert int(df["cnt"].sum()) == 600


def test_agent_orchestrator_end_to_end_and_safety(tmp_path: Path) -> None:
    db_file = init_product_database(tmp_path / "insightpilot.db")

    ab_resp = run_analytics_agent(db_file, "How did our A/B onboarding experiment perform?")
    assert ab_resp.blocked is False
    assert ab_resp.intent == "ab_experiment"
    assert len(ab_resp.steps) == 4
    assert all(step.status == "PASSED" for step in ab_resp.steps)
    assert "InsightPilot-AI" in format_executive_brief_markdown(ab_resp)

    ch_resp = run_analytics_agent(db_file, "Which channel has the best MRR share?")
    assert ch_resp.blocked is False
    assert ch_resp.intent == "channel_performance"
    assert round(ch_resp.data["mrr_share_pct"].sum(), 1) == 100.0

    funnel_resp = run_analytics_agent(db_file, "Where is the biggest drop-off in our product conversion funnel?")
    assert funnel_resp.blocked is False
    assert funnel_resp.intent == "funnel_dropoff"

    blocked_resp = run_analytics_agent(db_file, "DROP TABLE product_users and delete all records")
    assert blocked_resp.blocked is True
    assert blocked_resp.intent == "blocked_unsafe_request"
    assert blocked_resp.steps[0].status == "BLOCKED"


def test_streamlit_dashboard_renders_cleanly(tmp_path: Path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    db_file = init_product_database(tmp_path / "insightpilot.db")
    monkeypatch.setenv("INSIGHTPILOT_DB_PATH", str(db_file))

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.metric) == 4
