# Results (generated, synthetic data)

- Customers: 2400 (seed 17, fully synthetic)
- Observed synthetic churn rate: 14.6%
- Held-out test ROC-AUC: 0.876 on 480 customers
- Held-out precision / recall at 0.50: 0.725 / 0.382

| Risk tier | Customers | Share | Synthetic churn | Revenue at risk (6m, INR) | Scenario net value (6m, INR) |
|---|---:|---:|---:|---:|---:|
| critical | 70 | 2.9% | 88.6% | 201,965 | 18,854 |
| high | 88 | 3.7% | 64.8% | 192,643 | 12,557 |
| watch | 220 | 9.2% | 40.9% | 333,298 | 14,498 |
| healthy | 2022 | 84.2% | 7.0% | 691,277 | 0 |

## Retention action queue (non-healthy tiers)

- 171 customers — Service recovery: human callback and unresolved-issue check before any offer
- 120 customers — Win-back: personalised picks + pause-plan option instead of cancel
- 33 customers — Fit/quality check with easy exchange, then a curated replacement
- 25 customers — Re-onboarding: 2-minute value tour + first-order-of-month reminder
- 22 customers — Light-touch engagement nudge; no discount yet
- 6 customers — Payment-recovery help: retry link + UPI/card update reminder
- 1 customers — Targeted retention offer capped by revenue at risk

## Top 10 retention priorities

| Rank | Customer | City | Plan | Churn p | Revenue at risk 6m (INR) | Action |
|---:|---|---|---|---:|---:|---|
| 1 | IN-SYN-01574 | Hyderabad | Premium | 0.97 | 8,750 | Service recovery: human callback and unresolved-issue check before any offer |
| 2 | IN-SYN-00982 | Bengaluru | Premium | 0.96 | 8,607 | Payment-recovery help: retry link + UPI/card update reminder |
| 3 | IN-SYN-02214 | Hyderabad | Premium | 0.78 | 7,055 | Service recovery: human callback and unresolved-issue check before any offer |
| 4 | IN-SYN-01639 | Delhi NCR | Premium | 0.75 | 6,740 | Service recovery: human callback and unresolved-issue check before any offer |
| 5 | IN-SYN-00980 | Mumbai | Premium | 0.67 | 5,984 | Targeted retention offer capped by revenue at risk |
| 6 | IN-SYN-00087 | Ahmedabad | Premium | 0.64 | 5,800 | Win-back: personalised picks + pause-plan option instead of cancel |
| 7 | IN-SYN-01675 | Mumbai | Premium | 0.61 | 5,523 | Service recovery: human callback and unresolved-issue check before any offer |
| 8 | IN-SYN-00020 | Ahmedabad | Premium | 0.60 | 5,416 | Service recovery: human callback and unresolved-issue check before any offer |
| 9 | IN-SYN-00580 | Mumbai | Premium | 0.56 | 5,072 | Win-back: personalised picks + pause-plan option instead of cancel |
| 10 | IN-SYN-01736 | Mumbai | Premium | 0.53 | 4,785 | Service recovery: human callback and unresolved-issue check before any offer |

> Save-rates and intervention costs are explicit scenario assumptions for prioritisation, not measured uplift. No BigQuery/Colab stage was run to produce these numbers.
