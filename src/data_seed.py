"""Deterministic Product Funnel, A/B Experiment & Retention SQLite Builder."""

from __future__ import annotations

import random
import sqlite3
from pathlib import Path

CHANNELS: tuple[str, ...] = (
    "Organic Search",
    "LinkedIn Ads",
    "Partner Referral",
    "Paid Search",
)

PLAN_TIERS: tuple[str, ...] = ("Free", "Pro", "Enterprise")

SIGNUP_COHORTS: tuple[str, ...] = (
    "2026-07",
    "2026-08",
    "2026-09",
    "2026-10",
    "2026-11",
    "2026-12",
)

# Channel-specific behavioral conversion probabilities (activation, d30_retention, paid)
_CHANNEL_PROBS: dict[str, tuple[float, float, float]] = {
    "Organic Search": (0.64, 0.44, 0.24),
    "LinkedIn Ads": (0.58, 0.36, 0.21),
    "Partner Referral": (0.76, 0.54, 0.34),
    "Paid Search": (0.50, 0.29, 0.14),
}


def init_product_database(db_path: str | Path, num_users: int = 600, seed: int = 42) -> Path:
    """Create and deterministically populate product_users and feature_events tables."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    user_rows: list[tuple[object, ...]] = []
    feature_rows: list[tuple[object, ...]] = []

    for idx in range(1, num_users + 1):
        user_id = f"USR-{1000 + idx}"
        cohort = SIGNUP_COHORTS[(idx - 1) % len(SIGNUP_COHORTS)]
        channel = rng.choices(CHANNELS, weights=[0.30, 0.25, 0.20, 0.25], k=1)[0]
        exp_group = "variant_guided" if idx % 2 == 0 else "control"

        act_p, ret_p, paid_p = _CHANNEL_PROBS[channel]
        # Guided onboarding variant improves activation (+11pp) and paid conversion (+6pp)
        if exp_group == "variant_guided":
            act_p = min(0.95, act_p + 0.11)
            ret_p = min(0.90, ret_p + 0.08)
            paid_p = min(0.85, paid_p + 0.06)

        activated = 1 if rng.random() < act_p else 0
        retained_d30 = 1 if (activated == 1 and rng.random() < (ret_p / max(act_p, 0.01))) else 0
        converted_paid = 1 if (activated == 1 and rng.random() < (paid_p / max(act_p, 0.01))) else 0

        if converted_paid == 1:
            plan_tier = "Enterprise" if rng.random() < 0.22 else "Pro"
        else:
            plan_tier = "Free"

        monthly_revenue = 0.0
        if plan_tier == "Pro":
            monthly_revenue = 49.0
        elif plan_tier == "Enterprise":
            monthly_revenue = 249.0

        sessions_30d = rng.randint(8, 28) if retained_d30 else (rng.randint(2, 7) if activated else 1)
        support_tickets = rng.randint(0, 1) if exp_group == "variant_guided" else rng.randint(0, 3)

        user_rows.append(
            (
                user_id,
                cohort,
                channel,
                exp_group,
                plan_tier,
                1,  # signed_up
                activated,
                retained_d30,
                converted_paid,
                sessions_30d,
                support_tickets,
                monthly_revenue,
            )
        )

        # Track core product feature adoption for activated users
        if activated == 1:
            features = ("Dashboard Builder", "SQL Explorer", "Scheduled Digest")
            for feat in features:
                adopt_prob = 0.72 if feat == "Dashboard Builder" else (0.52 if feat == "SQL Explorer" else 0.35)
                if converted_paid == 1:
                    adopt_prob = min(0.95, adopt_prob + 0.20)
                if rng.random() < adopt_prob:
                    events = rng.randint(3, 18) if converted_paid else rng.randint(1, 7)
                    feature_rows.append((user_id, feat, events))

    with sqlite3.connect(path) as conn:
        cur = conn.cursor()
        cur.executescript(
            """
            DROP TABLE IF EXISTS feature_events;
            DROP TABLE IF EXISTS product_users;

            CREATE TABLE product_users (
                user_id TEXT PRIMARY KEY,
                signup_cohort TEXT NOT NULL,
                channel TEXT NOT NULL,
                experiment_group TEXT NOT NULL,
                plan_tier TEXT NOT NULL,
                signed_up INTEGER NOT NULL,
                activated INTEGER NOT NULL,
                retained_d30 INTEGER NOT NULL,
                converted_paid INTEGER NOT NULL,
                sessions_30d INTEGER NOT NULL,
                support_tickets INTEGER NOT NULL,
                monthly_revenue_usd REAL NOT NULL
            );

            CREATE TABLE feature_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                feature_name TEXT NOT NULL,
                event_count INTEGER NOT NULL,
                FOREIGN KEY (user_id) REFERENCES product_users (user_id)
            );
            """
        )
        cur.executemany(
            """
            INSERT INTO product_users VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            user_rows,
        )
        cur.executemany(
            """
            INSERT INTO feature_events (user_id, feature_name, event_count) VALUES (?, ?, ?)
            """,
            feature_rows,
        )
        conn.commit()

    return path
