# A Churn Score Is Not a Plan: Building a Retention Action Engine for Skill Ville

*Code Vipassana Season 17 — Skill Ville challenge submission*
*Repo: [add GitHub repo link before publishing] · Skill: `skills/retention-action-engine/SKILL.md` in the repo*

## Why I picked Project 1

I'm building toward a data analyst / data science career, so Project 1 of
Skill Ville — *Building End-to-End Churn & Revenue Models with the Gemini Data
Science Agent* — was the obvious pick. The upstream lab
([project-01-data-science-agent](https://github.com/AbiramiSukumaran/project-01-data-science-agent))
walks through a data scientist's day on Google Cloud: visual discovery in
BigQuery Data Canvas, EDA with the Gemini Data Science Agent in Colab
Enterprise, zero-copy ML with BigQuery DataFrames, a BigQuery ML boosted-tree
churn model with explainability, an `ARIMA_PLUS` revenue forecast, and Spark
segmentation, all on the synthetic AuraRetail dataset.

Reading the lab end to end, one gap stood out to me. The workflow finishes
with a churn probability and feature attributions — and then stops. In a real
job, that is exactly where the hard question starts: **who do we contact
first, what do we actually do for them, and how much revenue is on the line?**
So for the Skill Ville challenge — bring your own dataset, add a capability,
or extend the architecture — I did the first two.

## What I built

**1. My own dataset.** I generated 2,400 synthetic Indian subscription-commerce
customers across Mumbai, Delhi NCR, Bengaluru, Pune, Hyderabad, Chennai,
Kolkata, and Ahmedabad, on Basic (₹399), Plus (₹799), and Premium (₹1,499)
monthly plans. Each customer has tenure, recency, orders, return rate, support
tickets and escalations, CSAT, app sessions, payment failures, discount usage,
and a churn label. It is deterministic (seed 17), clearly synthetic, and
contains no real customer data. I deliberately included payment failures —
in India, a failed UPI/card auto-debit is a churn driver that a generic retail
dataset misses.

**2. A transparent churn model.** Instead of reaching for a library, I wrote
logistic regression in pure Python standard library: standardised features,
full-batch gradient descent, an 80/20 train/test split. That made every
coefficient inspectable, which matters when you later have to explain *why* a
customer is in the queue.

**3. The Retention Action Engine.** This is the new capability. For every
customer it produces:

- a **risk tier** — critical (p ≥ 0.70), high (≥ 0.50), watch (≥ 0.30), healthy;
- a **driver-first intervention** — payment-recovery help for repeated payment
  failures, a human service-recovery callback for escalated tickets or low
  CSAT, a fit/quality check for high return rates, a win-back with a
  pause-plan option for long inactivity, re-onboarding for low engagement,
  and *no discount* for healthy customers;
- **6-month revenue at risk** (`churn probability × monthly fee × 6`), which
  is also the priority ranking — a medium-risk Premium customer can outrank a
  high-risk Basic customer;
- a **scenario net value** using explicit assumed save-rates and intervention
  costs, labelled as assumptions, not measured uplift.

**4. A reusable Agent Skill.** `skills/retention-action-engine/SKILL.md`
captures the workflow and guardrails so an AI coding agent can repeat it on
any scored customer table — including the upstream lab's BigQuery ML output.
I also wrote `sql/bigquery_port.sql`, which expresses the same action layer
as a BigQuery view over `ML.PREDICT`, ready to run once my Skill Ville credits
and Google Cloud project are set up.

## What the numbers said

Running it locally (Python stdlib only, 7 unit tests passing):

- Synthetic churn rate: **14.6%** across 2,400 customers.
- Held-out test ROC-AUC: **0.876**, with precision 0.725 and recall 0.382 at
  a 0.50 threshold. The recall is a good talking point: at that threshold the
  model is conservative, which is why the watch tier (p ≥ 0.30) exists — for
  retention, missing a saveable customer usually costs more than a light-touch
  nudge to a safe one.
- Strongest drivers: recency, app sessions, support tickets, CSAT, and recent
  orders — behaviour and service quality, not plan price.
- The tiers separated cleanly: 70 critical customers churned at 88.6% in the
  synthetic labels, 88 high at 64.8%, 220 watch at 40.9%, and 2,022 healthy at
  7.0%.
- About **₹7.28 lakh** of 6-month revenue sat in the actionable tiers.
- My favourite finding: the single biggest queue was **171 customers who need
  service recovery before any offer**. A model that only outputs a score
  would have sent many of them a discount coupon while their ticket was still
  unresolved. The driver-first rule is the whole point of the extension.

## What I have not done yet — honestly

The cloud stages of the upstream lab (Data Canvas, Colab Enterprise with the
Gemini Data Science Agent, BigFrames, BigQuery ML, Spark) still need my Skill
Ville credits claimed and a Google Cloud project with billing enabled, so I
have not run them and I am not claiming cloud screenshots or BQML metrics.
The local model is a transparent stand-in; the BigQuery port is written and
ready to execute against the real boosted-tree model, and comparing its
attributions with my logistic coefficients is the first thing I want to do
once the project is live. One more honest note: the upstream repo's own
validation script passed its data, notebook, shell, and SQL checks locally,
then failed on a missing `docs/BLOG_POST.md` — a small reminder to always run
the tests before trusting the README.

## Try it

```bash
python3 src/retention_engine.py
python3 -m unittest discover -s tests -v
```

Then open `results/RESULTS.md` for the tier summary and top-10 retention
queue, and `results/customers_scored.csv` for the full ranked list.

## What I learned

A churn model is a ranking device, not a retention strategy. The value shows
up when you combine the probability with the *reason* a customer is drifting
and the *revenue* attached to them — and when you are explicit about which
numbers are measured and which are assumptions waiting for an experiment.
That decision layer, packaged as a Skill an agent can reuse, is my Skill Ville
contribution.
