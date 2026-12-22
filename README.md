# InsightPilot-AI — Agentic Product Analytics & A/B Experiment Workbench

[![InsightPilot-AI CI](https://github.com/manjesh694/InsightPilot-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/manjesh694/InsightPilot-AI/actions/workflows/ci.yml)

**InsightPilot-AI** is an **Agentic Business & Product Analytics Copilot** combining a **4-stage guardrailed AI SQL pipeline**, **two-proportion Z-test A/B experimentation**, **end-to-end product conversion funnels**, and **SQLite Window Function cohort analytics** inside an interactive Streamlit & Plotly workbench.

## Architecture

```mermaid
flowchart LR
    U["Business Question / Prompt"] --> P["1. Intent & Safety Planner"]
    P -->|Unsafe Keyword e.g. DROP/DELETE| B["Policy Block + Safe Guidance"]
    P -->|Safe Analytical Intent| G["2. Read-Only SQL Guardrail (?mode=ro)"]
    G --> V["3. Python Statistical Verifier (Z-test / Funnel)"]
    V --> W["4. Grounded Executive Brief (.md Export)"]
```

## Key Capabilities
- **4-Step Traceable Agentic Orchestrator (`src/agent_orchestrator.py`):**
  1. **Intent & Safety Planner:** Routes business questions to parameterized analytical CTE/Window SQL queries while blocking destructive instructions (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`) before execution.
  2. **Read-Only SQL Guardrail (`src/sql_guardrail.py`):** Validates single-statement `SELECT` / `WITH` queries, rejects SQL comments (`--`, `/* */`) and stacked `;` injections, enforces `LIMIT` bounds, and connects via SQLite read-only URI (`?mode=ro`).
  3. **Statistical Verifier (`src/stats_engine.py`):** Computes exact two-tailed two-proportion Z-test statistics (`z_score`, `p_value`, lift pp, 95% confidence decision) and stage-by-stage product funnel drop-offs in Python—preventing hallucinated metrics.
  4. **Grounded Executive Brief Writer:** Generates auditable insights strictly from verified SQL outputs with one-click Markdown export.
- **Interactive Streamlit Dashboard (`app.py`):**
  - **Agentic SQL Copilot:** Preset questions, direct read-only SQL mode, unsafe prompt simulation, and step-by-step trace audit.
  - **Product Conversion Funnel:** Interactive channel-filtered funnel (`Signed Up -> Activated -> D30 Retained -> Paid`).
  - **A/B Experiment Lab:** Live Control vs. Guided Onboarding evaluation plus an interactive *What-If* A/B statistical significance simulator.
  - **Retention & Feature Adoption:** Monthly cohort tracking and feature-to-paid conversion attribution.

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
streamlit run app.py
```
