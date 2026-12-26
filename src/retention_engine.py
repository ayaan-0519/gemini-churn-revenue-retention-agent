#!/usr/bin/env python3
"""Skill Ville Project 1 extension: retention actions on top of churn scoring.

Original, stdlib-only extension built for the Code Vipassana Season 17
Skill Ville challenge. It brings a new, clearly synthetic Indian
subscription-commerce dataset and adds the capability the upstream AuraRetail
lab stops short of: turning a churn probability into a prioritised retention
queue with a recommended intervention and revenue-at-risk estimate.

Upstream lab: https://github.com/AbiramiSukumaran/project-01-data-science-agent
No cloud service is called by this module.
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

CITIES = [
    ("Mumbai", 0.22), ("Delhi NCR", 0.18), ("Bengaluru", 0.17),
    ("Pune", 0.11), ("Hyderabad", 0.11), ("Chennai", 0.08),
    ("Kolkata", 0.07), ("Ahmedabad", 0.06),
]
PLANS = [("Basic", 399), ("Plus", 799), ("Premium", 1499)]
PLAN_WEIGHTS = [0.46, 0.38, 0.16]

FEATURES = [
    "tenure_months", "monthly_fee_inr", "is_premium", "orders_90d",
    "recency_days", "return_rate", "support_tickets_90d",
    "escalated_tickets", "avg_csat", "app_sessions_30d",
    "payment_failures_90d", "discount_pct_used", "email_opt_in",
]

# Scenario assumptions for planning only. These are NOT measured uplift.
SAVE_RATE = {"critical": 0.18, "high": 0.12, "watch": 0.06, "healthy": 0.0}
INTERVENTION_COST_INR = {"critical": 250, "high": 120, "watch": 25, "healthy": 0}


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def generate_customers(n: int = 2400, seed: int = 17) -> list[dict]:
    """Deterministic synthetic customers. No real person or company data."""
    rng = random.Random(seed)
    rows: list[dict] = []
    city_names = [c for c, _ in CITIES]
    city_weights = [w for _, w in CITIES]

    for i in range(1, n + 1):
        city = rng.choices(city_names, weights=city_weights, k=1)[0]
        plan, fee = rng.choices(PLANS, weights=PLAN_WEIGHTS, k=1)[0]
        tenure = max(1, min(48, int(rng.expovariate(1 / 14.0)) + 1))
        # Latent satisfaction/engagement drives both behaviour and churn.
        health = rng.gauss(0.0, 1.0) + (0.45 if plan == "Premium" else 0.15 if plan == "Plus" else -0.1)
        health += min(tenure, 24) / 60.0

        orders_90d = max(0, min(18, int(round(4.5 + 1.8 * health + rng.gauss(0, 1.8)))))
        recency = int(max(1, min(180, rng.gauss(38 - 16 * health, 24))))
        return_rate = round(max(0.0, min(0.8, rng.gauss(0.14 - 0.05 * health, 0.09))), 3)
        tickets = max(0, min(8, int(rng.expovariate(1 / max(0.25, 1.15 - 0.45 * health))) if rng.random() < 0.6 else 0))
        escalated = sum(1 for _ in range(tickets) if rng.random() < max(0.05, 0.28 - 0.10 * health))
        csat = round(max(1.0, min(5.0, rng.gauss(3.9 + 0.55 * health - 0.45 * escalated, 0.55))), 2)
        sessions = max(0, min(60, int(round(14 + 7 * health + rng.gauss(0, 6)))))
        pay_fail = max(0, min(5, int(rng.expovariate(1 / 0.55)) if rng.random() < 0.32 - 0.06 * health else 0))
        discount = round(max(0.0, min(45.0, rng.gauss(12 - 3 * health, 8))), 1)
        opt_in = 1 if rng.random() < 0.68 + 0.08 * health else 0

        logit = (
            -1.05
            + 0.022 * (recency - 35)
            - 0.16 * orders_90d
            + 1.7 * return_rate
            + 0.34 * tickets
            + 0.55 * escalated
            - 0.62 * (csat - 3.8)
            - 0.045 * sessions
            + 0.52 * pay_fail
            + 0.018 * discount
            - 0.035 * min(tenure, 24)
            - 0.30 * opt_in
            + rng.gauss(0, 0.35)
        )
        churned = 1 if rng.random() < sigmoid(logit) else 0
        rows.append({
            "customer_id": f"IN-SYN-{i:05d}",
            "city": city,
            "plan": plan,
            "tenure_months": tenure,
            "monthly_fee_inr": fee,
            "is_premium": 1 if plan == "Premium" else 0,
            "orders_90d": orders_90d,
            "recency_days": recency,
            "return_rate": return_rate,
            "support_tickets_90d": tickets,
            "escalated_tickets": escalated,
            "avg_csat": csat,
            "app_sessions_30d": sessions,
            "payment_failures_90d": pay_fail,
            "discount_pct_used": discount,
            "email_opt_in": opt_in,
            "churned": churned,
        })
    return rows


def _standardise(train: list[dict]) -> tuple[dict, dict]:
    means, stds = {}, {}
    for f in FEATURES:
        vals = [float(r[f]) for r in train]
        mu = sum(vals) / len(vals)
        var = sum((v - mu) ** 2 for v in vals) / len(vals)
        means[f], stds[f] = mu, math.sqrt(var) or 1.0
    return means, stds


def _vector(row: dict, means: dict, stds: dict) -> list[float]:
    return [(float(row[f]) - means[f]) / stds[f] for f in FEATURES]


def train_logistic(train: list[dict], epochs: int = 600, lr: float = 0.25, l2: float = 0.01):
    """Transparent logistic regression by full-batch gradient descent."""
    means, stds = _standardise(train)
    X = [_vector(r, means, stds) for r in train]
    y = [int(r["churned"]) for r in train]
    w = [0.0] * len(FEATURES)
    b = math.log(max(1e-6, sum(y) / len(y)) / max(1e-6, 1 - sum(y) / len(y)))
    for _ in range(epochs):
        grad_w = [0.0] * len(w)
        grad_b = 0.0
        for xi, yi in zip(X, y):
            p = sigmoid(b + sum(wj * xj for wj, xj in zip(w, xi)))
            err = p - yi
            grad_b += err
            for j, xj in enumerate(xi):
                grad_w[j] += err * xj
        n = len(X)
        b -= lr * grad_b / n
        for j in range(len(w)):
            w[j] -= lr * (grad_w[j] / n + l2 * w[j])
    return {"weights": w, "bias": b, "means": means, "stds": stds}


def predict(model: dict, row: dict) -> float:
    x = _vector(row, model["means"], model["stds"])
    return sigmoid(model["bias"] + sum(w * xj for w, xj in zip(model["weights"], x)))


def auc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def evaluate(model: dict, rows: list[dict], threshold: float = 0.5) -> dict:
    scores = [predict(model, r) for r in rows]
    labels = [int(r["churned"]) for r in rows]
    tp = sum(1 for s, y in zip(scores, labels) if s >= threshold and y == 1)
    fp = sum(1 for s, y in zip(scores, labels) if s >= threshold and y == 0)
    fn = sum(1 for s, y in zip(scores, labels) if s < threshold and y == 1)
    tn = sum(1 for s, y in zip(scores, labels) if s < threshold and y == 0)
    return {
        "n": len(rows), "churn_rate": round(sum(labels) / len(labels), 4),
        "roc_auc": round(auc(scores, labels), 4),
        "precision_at_0_5": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "recall_at_0_5": round(tp / (tp + fn), 4) if tp + fn else 0.0,
        "confusion_at_0_5": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def risk_tier(p: float) -> str:
    if p >= 0.70:
        return "critical"
    if p >= 0.50:
        return "high"
    if p >= 0.30:
        return "watch"
    return "healthy"


def recommend(row: dict, p: float) -> tuple[str, str]:
    """Driver-first intervention. Returns (action, reason)."""
    tier = risk_tier(p)
    if tier == "healthy":
        return ("No discount; loyalty/referral nudge only", "low churn risk — avoid training discount-seeking")
    if int(row["payment_failures_90d"]) >= 2:
        return ("Payment-recovery help: retry link + UPI/card update reminder", "repeated payment failures")
    if int(row["escalated_tickets"]) >= 1 or float(row["avg_csat"]) <= 2.5:
        return ("Service recovery: human callback and unresolved-issue check before any offer", "escalated support / low CSAT")
    if float(row["return_rate"]) >= 0.30:
        return ("Fit/quality check with easy exchange, then a curated replacement", "high return rate")
    if int(row["recency_days"]) >= 60:
        return ("Win-back: personalised picks + pause-plan option instead of cancel", "long inactivity")
    if int(row["app_sessions_30d"]) <= 4:
        return ("Re-onboarding: 2-minute value tour + first-order-of-month reminder", "low app engagement")
    if tier in {"critical", "high"}:
        return ("Targeted retention offer capped by revenue at risk", "high overall churn probability")
    return ("Light-touch engagement nudge; no discount yet", "watch tier, no single dominant driver")


def score_customers(model: dict, rows: list[dict]) -> list[dict]:
    scored = []
    for r in rows:
        p = predict(model, r)
        tier = risk_tier(p)
        action, reason = recommend(r, p)
        at_risk_6m = p * float(r["monthly_fee_inr"]) * 6
        expected_saved = at_risk_6m * SAVE_RATE[tier]
        cost = INTERVENTION_COST_INR[tier]
        scored.append({
            **r,
            "churn_probability": round(p, 4),
            "risk_tier": tier,
            "recommended_action": action,
            "action_reason": reason,
            "revenue_at_risk_6m_inr": round(at_risk_6m, 2),
            "intervention_cost_inr": cost,
            "scenario_expected_saved_6m_inr": round(expected_saved, 2),
            "scenario_net_value_6m_inr": round(expected_saved - cost, 2),
            "priority_rank_basis_inr": round(at_risk_6m, 2),
        })
    scored.sort(key=lambda r: r["priority_rank_basis_inr"], reverse=True)
    for rank, r in enumerate(scored, start=1):
        r["retention_priority_rank"] = rank
    return scored


def summarise(scored: list[dict]) -> dict:
    tiers: dict[str, dict] = {}
    for tier in ["critical", "high", "watch", "healthy"]:
        group = [r for r in scored if r["risk_tier"] == tier]
        tiers[tier] = {
            "customers": len(group),
            "share_pct": round(100 * len(group) / len(scored), 1) if scored else 0.0,
            "observed_churn_rate_synthetic": round(sum(int(r["churned"]) for r in group) / len(group), 4) if group else 0.0,
            "monthly_revenue_inr": sum(float(r["monthly_fee_inr"]) for r in group),
            "revenue_at_risk_6m_inr": round(sum(float(r["revenue_at_risk_6m_inr"]) for r in group), 2),
            "scenario_net_value_6m_inr": round(sum(float(r["scenario_net_value_6m_inr"]) for r in group), 2),
        }
    actions: dict[str, int] = defaultdict(int)
    for r in scored:
        if r["risk_tier"] != "healthy":
            actions[r["recommended_action"]] += 1
    by_city: dict[str, dict] = {}
    for city in sorted({r["city"] for r in scored}):
        group = [r for r in scored if r["city"] == city]
        by_city[city] = {
            "customers": len(group),
            "avg_churn_probability": round(sum(float(r["churn_probability"]) for r in group) / len(group), 4),
            "revenue_at_risk_6m_inr": round(sum(float(r["revenue_at_risk_6m_inr"]) for r in group), 2),
        }
    return {"risk_tiers": tiers, "action_queue_counts": dict(sorted(actions.items(), key=lambda kv: -kv[1])),
            "by_city": by_city}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run(root: Path, n: int = 2400, seed: int = 17) -> dict:
    rows = generate_customers(n=n, seed=seed)
    shuffled = rows[:]
    random.Random(seed + 1).shuffle(shuffled)
    test = shuffled[::5]
    train = [r for i, r in enumerate(shuffled) if i % 5 != 0]
    model = train_logistic(train)
    metrics = {"train": evaluate(model, train), "test": evaluate(model, test)}
    coefficients = sorted(
        ({"feature": f, "standardised_coefficient": round(w, 4)}
         for f, w in zip(FEATURES, model["weights"])),
        key=lambda d: abs(d["standardised_coefficient"]), reverse=True,
    )
    scored = score_customers(model, rows)
    summary = summarise(scored)
    result = {
        "dataset": {"customers": n, "seed": seed, "synthetic": True,
                    "observed_churn_rate": round(sum(int(r["churned"]) for r in rows) / len(rows), 4)},
        "metrics": metrics,
        "coefficients_ranked": coefficients,
        **summary,
        "assumptions": {"save_rate_by_tier": SAVE_RATE,
                        "intervention_cost_inr_by_tier": INTERVENTION_COST_INR,
                        "note": "Scenario assumptions for prioritisation, not measured uplift."},
    }
    write_csv(root / "data" / "synthetic_customers.csv", rows)
    write_csv(root / "results" / "customers_scored.csv", scored)
    tier_rows = [{"risk_tier": k, **v} for k, v in summary["risk_tiers"].items()]
    write_csv(root / "results" / "segment_summary.csv", tier_rows)
    (root / "results").mkdir(parents=True, exist_ok=True)
    (root / "results" / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (root / "results" / "RESULTS.md").write_text(render_results(result, scored), encoding="utf-8")
    return result


def render_results(result: dict, scored: list[dict]) -> str:
    m = result["metrics"]["test"]
    lines = [
        "# Results (generated, synthetic data)",
        "",
        f"- Customers: {result['dataset']['customers']} (seed {result['dataset']['seed']}, fully synthetic)",
        f"- Observed synthetic churn rate: {result['dataset']['observed_churn_rate']:.1%}",
        f"- Held-out test ROC-AUC: {m['roc_auc']:.3f} on {m['n']} customers",
        f"- Held-out precision / recall at 0.50: {m['precision_at_0_5']:.3f} / {m['recall_at_0_5']:.3f}",
        "",
        "| Risk tier | Customers | Share | Synthetic churn | Revenue at risk (6m, INR) | Scenario net value (6m, INR) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tier, v in result["risk_tiers"].items():
        lines.append(
            f"| {tier} | {v['customers']} | {v['share_pct']:.1f}% | "
            f"{v['observed_churn_rate_synthetic']:.1%} | {v['revenue_at_risk_6m_inr']:,.0f} | "
            f"{v['scenario_net_value_6m_inr']:,.0f} |"
        )
    lines += ["", "## Retention action queue (non-healthy tiers)", ""]
    for action, count in result["action_queue_counts"].items():
        lines.append(f"- {count} customers — {action}")
    lines += ["", "## Top 10 retention priorities", "",
              "| Rank | Customer | City | Plan | Churn p | Revenue at risk 6m (INR) | Action |",
              "|---:|---|---|---|---:|---:|---|"]
    for r in scored[:10]:
        lines.append(
            f"| {r['retention_priority_rank']} | {r['customer_id']} | {r['city']} | {r['plan']} | "
            f"{r['churn_probability']:.2f} | {r['revenue_at_risk_6m_inr']:,.0f} | {r['recommended_action']} |"
        )
    lines += ["", "> Save-rates and intervention costs are explicit scenario assumptions for "
              "prioritisation, not measured uplift. No BigQuery/Colab stage was run to produce these numbers."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = run(root)
    print(json.dumps({"dataset": out["dataset"], "test_metrics": out["metrics"]["test"],
                      "risk_tiers": out["risk_tiers"]}, indent=2))
