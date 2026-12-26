-- Retention Action Engine: BigQuery port (NOT YET RUN).
-- Original extension SQL for Skill Ville Project 1. It assumes the upstream
-- lab's churn model already exists and adds the decision layer on top of
-- ML.PREDICT output. Replace {{PROJECT_ID}} and {{BQ_DATASET}} after credits
-- and a GCP project are available, and verify column names against
-- INFORMATION_SCHEMA.COLUMNS before running. Do not treat this file as
-- evidence that any BigQuery stage has executed.

CREATE OR REPLACE VIEW `{{PROJECT_ID}}.{{BQ_DATASET}}.v_retention_queue` AS
WITH scored AS (
  SELECT
    customer_id,
    net_lifetime_spend_usd,
    recency_days,
    return_rate,
    escalated_tickets,
    avg_csat_score,
    web_events_90d,
    predicted_churned,
    -- ML.PREDICT returns a probability array for classifiers; pick churned=1.
    (SELECT prob FROM UNNEST(predicted_churned_probs) WHERE label = 1) AS churn_probability
  FROM ML.PREDICT(
    MODEL `{{PROJECT_ID}}.{{BQ_DATASET}}.churn_boosted_tree_v1`,
    TABLE `{{PROJECT_ID}}.{{BQ_DATASET}}.v_customer_churn_features`
  )
)
SELECT
  customer_id,
  ROUND(churn_probability, 4) AS churn_probability,
  CASE
    WHEN churn_probability >= 0.70 THEN 'critical'
    WHEN churn_probability >= 0.50 THEN 'high'
    WHEN churn_probability >= 0.30 THEN 'watch'
    ELSE 'healthy'
  END AS risk_tier,
  CASE
    WHEN churn_probability < 0.30 THEN 'No discount; loyalty/referral nudge only'
    WHEN escalated_tickets >= 1 OR avg_csat_score <= 2.5
      THEN 'Service recovery: human callback before any offer'
    WHEN return_rate >= 0.30 THEN 'Fit/quality check with easy exchange'
    WHEN recency_days >= 60 THEN 'Win-back with pause-plan option'
    WHEN web_events_90d <= 4 THEN 'Re-onboarding / engagement nudge'
    ELSE 'Targeted retention offer capped by revenue at risk'
  END AS recommended_action,
  -- Proxy only: lifetime spend is not monthly revenue. Replace with a real
  -- monthly-revenue column when the source schema provides one.
  ROUND(churn_probability * net_lifetime_spend_usd, 2) AS spend_at_risk_proxy_usd
FROM scored
ORDER BY spend_at_risk_proxy_usd DESC;
