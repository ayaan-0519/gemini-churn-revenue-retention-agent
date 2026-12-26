#!/usr/bin/env python3
"""Stdlib unittest suite: python3 -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import retention_engine as re_  # noqa: E402


class TestRetentionEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = re_.generate_customers(n=600, seed=17)
        cls.model = re_.train_logistic(cls.rows[:480])
        cls.scored = re_.score_customers(cls.model, cls.rows)

    def test_deterministic_generation(self):
        again = re_.generate_customers(n=600, seed=17)
        self.assertEqual(self.rows, again)

    def test_churn_rate_is_plausible(self):
        rate = sum(r["churned"] for r in self.rows) / len(self.rows)
        self.assertTrue(0.05 < rate < 0.45, rate)

    def test_probabilities_and_tiers(self):
        for r in self.scored:
            self.assertTrue(0.0 <= r["churn_probability"] <= 1.0)
            self.assertEqual(r["risk_tier"], re_.risk_tier(r["churn_probability"]))
            self.assertGreaterEqual(r["revenue_at_risk_6m_inr"], 0)

    def test_priority_rank_is_sorted_by_revenue_at_risk(self):
        risks = [r["revenue_at_risk_6m_inr"] for r in self.scored]
        self.assertEqual(risks, sorted(risks, reverse=True))
        self.assertEqual([r["retention_priority_rank"] for r in self.scored],
                         list(range(1, len(self.scored) + 1)))

    def test_driver_first_recommendations(self):
        base = dict(self.rows[0])
        base.update(payment_failures_90d=3, escalated_tickets=0, avg_csat=4.5)
        action, _ = re_.recommend(base, 0.8)
        self.assertIn("Payment-recovery", action)
        base.update(payment_failures_90d=0, escalated_tickets=1)
        action, _ = re_.recommend(base, 0.8)
        self.assertIn("Service recovery", action)
        action, _ = re_.recommend(base, 0.1)
        self.assertIn("No discount", action)

    def test_model_beats_chance_on_held_out_rows(self):
        metrics = re_.evaluate(self.model, self.rows[480:])
        self.assertGreater(metrics["roc_auc"], 0.65)

    def test_summary_covers_every_customer(self):
        summary = re_.summarise(self.scored)
        total = sum(v["customers"] for v in summary["risk_tiers"].values())
        self.assertEqual(total, len(self.scored))


if __name__ == "__main__":
    unittest.main()
