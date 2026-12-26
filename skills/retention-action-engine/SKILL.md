---
name: retention-action-engine
description: >-
  Turn churn probabilities into a prioritised retention queue with a
  driver-first intervention, revenue-at-risk estimate, and explicit scenario
  assumptions. Use after a churn model (BigQuery ML, BigFrames, or the local
  logistic model in this repo) has scored customers, when the user asks who to
  contact first, what retention action to take, or how much revenue is at risk.
  Extends Code Vipassana Season 17 Skill Ville Project 1 (AuraRetail churn).
---

# Retention Action Engine

A churn score alone does not tell a team what to do on Monday morning. This
skill adds the decision layer on top of Project 1's churn modelling: risk
tier → dominant driver → recommended intervention → revenue at risk →
priority rank.

## Inputs

A scored customer table with, at minimum: customer id, churn probability,
monthly revenue per customer, and driver fields equivalent to recency,
return rate, support tickets/escalations, CSAT, engagement, and payment
failures. In this repo those come from `src/retention_engine.py`; in Google
Cloud they come from BigQuery ML `ML.PREDICT` / `ML.EXPLAIN_PREDICT` over a
customer-360 feature view (see `sql/bigquery_port.sql`).

## Workflow

1. **Verify the scores first.** Check row count, probability range [0, 1],
   missing driver fields, and whether the label/score definition matches the
   business question. Never rank customers on unverified scores.
2. **Tier the risk.** critical ≥ 0.70, high ≥ 0.50, watch ≥ 0.30, otherwise
   healthy. State the thresholds; do not silently move them.
3. **Pick the intervention by dominant driver, not by score alone:**
   - ≥2 payment failures → payment-recovery help before any discount.
   - Escalated ticket or CSAT ≤ 2.5 → human service recovery first.
   - Return rate ≥ 0.30 → fit/quality check and easy exchange.
   - Recency ≥ 60 days → win-back with a pause-plan option.
   - Very low engagement → re-onboarding, not an offer.
   - Healthy tier → no discount; loyalty/referral only.
4. **Quantify revenue at risk** as `churn_probability × monthly_revenue ×
   horizon_months` (6 months in this repo) and rank the queue by it, so a
   medium-risk Premium customer can outrank a high-risk low-fee customer.
5. **Label every assumption.** Save-rates and intervention costs are scenario
   inputs for prioritisation, never measured uplift. Report them next to any
   "expected saved revenue" number.
6. **Close the loop.** Recommend logging the action taken and the outcome so
   the next run can replace assumed save-rates with observed ones, ideally
   with a holdout group.

## Guardrails

- Never present synthetic-data results as real business results.
- Never claim BigQuery, Colab Enterprise, BigFrames, or Spark stages ran
  unless job history / cell output proves it.
- Do not improvise SQL column names. Read the actual schema or
  `INFORMATION_SCHEMA.COLUMNS` before writing a query.
- Do not put project IDs, credentials, or customer PII in tracked files.
- A discount is the last resort, capped by revenue at risk — fixing a payment
  failure or an unresolved ticket usually matters more.
- Human review before contacting critical-tier customers; automated offers
  must respect opt-outs (`email_opt_in`).

## Mapping to Project 1 stages

| Project 1 stage | This extension |
|---|---|
| Customer-360 feature view (`v_customer_churn_features`) | Same feature idea, new synthetic Indian subscription dataset |
| BigQuery ML boosted-tree churn + `ML.EXPLAIN_PREDICT` | Local transparent logistic model now; `sql/bigquery_port.sql` ports the action layer to BQML output |
| Gemini Data Science Agent prompts | This skill is the reusable prompt/workflow an agent follows after scoring |
| Revenue forecast (`ARIMA_PLUS`) | Revenue-at-risk per customer and per tier, the retention-side counterpart |
