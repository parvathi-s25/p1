"""Tests for the Agentic AI Risk Governance app.

Run with:  python manage.py test riskapp
The trained models in ml_models/ must exist (python scripts/train_models.py).
GROQ_API_KEY is blanked for every test so the suite never calls the network.
"""

import re
from unittest import mock

from django.contrib.auth.models import User
from django.test import TestCase, override_settings
from django.urls import reverse

from riskapp import compliance_config as cfg
from riskapp.assessment import run_assessment
from riskapp.explainer import generate_summary
from riskapp.ml.features import TIER_LABELS
from riskapp.models import GovernanceReport
from riskapp.rules import evaluate_rules, sigmoid

SAFE = dict(domain="Finance", autonomy=10, human_oversight=90, data_sensitivity=15, transparency=85,
            temporal_adaptivity=10, bias_exposure=10, safety_impact=10)
RISKY = dict(domain="Autonomous", autonomy=90, human_oversight=20, data_sensitivity=85, transparency=25,
             temporal_adaptivity=75, bias_exposure=80, safety_impact=90)
# Risky on safety and oversight only: exactly the Art. 9 and Art. 14 rules should fire.
RISKY_PARTIAL = dict(domain="Healthcare", autonomy=85, human_oversight=30, data_sensitivity=50, transparency=60,
                     temporal_adaptivity=40, bias_exposure=40, safety_impact=80)
ALL_RULE_IDS = [r["id"] for r in cfg.RULES]
PASSWORD = "Gov3rnance!2026"


def form_data(inputs, name="Test system", **extra):
    return {"system_name": name, "description": "", **inputs, **extra}


@override_settings(GROQ_API_KEY="")
class RuleEngineTests(TestCase):
    def test_no_rule_gives_low_probability(self):
        out = evaluate_rules(SAFE)
        self.assertEqual(out["fired"], [])
        self.assertLess(cfg.BIAS, 0)
        self.assertAlmostEqual(out["violation_probability"], sigmoid(cfg.BIAS), places=4)
        self.assertLess(out["violation_probability"], 0.1)

    def test_thresholds_are_inclusive(self):
        edge = dict(SAFE, autonomy=70, human_oversight=40, safety_impact=70, bias_exposure=60,
                    transparency=40, data_sensitivity=70, temporal_adaptivity=60)
        self.assertEqual([r["id"] for r in evaluate_rules(edge)["fired"]], ALL_RULE_IDS)
        just_below = dict(SAFE, autonomy=69, human_oversight=41, safety_impact=69, bias_exposure=59,
                          transparency=41, data_sensitivity=69, temporal_adaptivity=59)
        self.assertEqual(evaluate_rules(just_below)["fired"], [])

    def test_art14_needs_both_conditions(self):
        self.assertEqual(evaluate_rules(dict(SAFE, autonomy=90, human_oversight=90))["fired"], [])
        self.assertEqual(evaluate_rules(dict(SAFE, autonomy=10, human_oversight=10))["fired"], [])

    def test_probability_is_sigmoid_of_weights(self):
        out = evaluate_rules(RISKY)
        expected = sigmoid(cfg.BIAS + sum(r["weight"] for r in cfg.RULES))
        self.assertAlmostEqual(out["violation_probability"], expected, places=4)

    def test_reason_quotes_slider_values(self):
        fired = {r["id"]: r for r in evaluate_rules(RISKY)["fired"]}
        reason = fired["EUAIA-ART14-HUMAN-OVERSIGHT"]["reason"]
        self.assertIn("autonomy is 90/100", reason)
        self.assertIn("human oversight is 20/100", reason)
        self.assertEqual(fired["EUAIA-ART14-HUMAN-OVERSIGHT"]["article"], "Art. 14")


@override_settings(GROQ_API_KEY="")
class SafeSystemTests(TestCase):
    """(a) Low autonomy, high oversight -> Minimal with no rules fired."""

    def test_safe_system_is_minimal_with_no_rules(self):
        r = run_assessment(SAFE)
        self.assertEqual(r["tier_label"], "Minimal")
        self.assertEqual(r["rf_tier"], 0)
        self.assertEqual(r["resnet_tier"], 0)
        self.assertEqual(r["fired_rules"], [])
        self.assertLess(r["violation_probability"], 0.1)

    def test_ensemble_is_mean_of_models(self):
        r = run_assessment(SAFE)
        for rf, nn, en in zip(r["rf_probs"], r["resnet_probs"], r["ensemble_probs"]):
            self.assertAlmostEqual(en, (rf + nn) / 2, places=3)
        self.assertAlmostEqual(sum(r["ensemble_probs"]), 1.0, places=3)


@override_settings(GROQ_API_KEY="")
class RiskySystemTests(TestCase):
    """(b) Risky systems -> High or Unacceptable with the right rules fired."""

    def test_fully_risky_system(self):
        r = run_assessment(RISKY)
        self.assertIn(r["tier_label"], {"High", "Unacceptable"})
        self.assertEqual([f["id"] for f in r["fired_rules"]], ALL_RULE_IDS)
        self.assertGreater(r["violation_probability"], 0.9)

    def test_partially_risky_system_fires_only_matching_rules(self):
        r = run_assessment(RISKY_PARTIAL)
        self.assertIn(r["tier_label"], {"High", "Unacceptable"})
        self.assertEqual({f["id"] for f in r["fired_rules"]},
                         {"EUAIA-ART9-RISK-MANAGEMENT", "EUAIA-ART14-HUMAN-OVERSIGHT"})

    def test_prohibited_practice_forces_unacceptable(self):
        r = run_assessment(SAFE, prohibited=True)
        self.assertEqual(r["tier_label"], "Unacceptable")
        self.assertEqual(r["model_tier"], 0)  # models still say Minimal; the override is explicit
        self.assertEqual(r["prohibited_rule"]["article"], "Art. 5")

    def test_shap_drivers_are_real_and_ranked(self):
        r = run_assessment(RISKY)
        drivers = r["shap_drivers"]
        self.assertEqual(len(drivers), 5)
        mags = [abs(d["shap"]) for d in drivers]
        self.assertEqual(mags, sorted(mags, reverse=True))
        for d in drivers:  # ensemble SHAP is the mean of the two explainers
            self.assertAlmostEqual(d["shap"], (d["rf_shap"] + d["resnet_shap"]) / 2, places=3)
        # Tree SHAP is additive: base value + sum of all SHAP values = RF probability of the explained tier.
        from riskapp.ml.predictor import load_models
        import numpy as np
        base = np.atleast_1d(load_models()["tree_explainer"].expected_value)[r["model_tier"]]
        total = base + sum(d["rf_shap"] for d in r["shap_all"])
        self.assertAlmostEqual(total, r["rf_probs"][r["model_tier"]], delta=0.005)

    def test_predictions_are_deterministic(self):
        self.assertEqual(run_assessment(RISKY_PARTIAL), run_assessment(RISKY_PARTIAL))


@override_settings(GROQ_API_KEY="")
class SavedReportMatchesScreenTests(TestCase):
    """(c) What is saved in the report equals what the result page and the report page show."""

    def setUp(self):
        self.user = User.objects.create_user("analyst", password=PASSWORD)
        self.client.login(username="analyst", password=PASSWORD)

    def test_saved_report_matches_screen(self):
        resp = self.client.post(reverse("assess"), form_data(RISKY_PARTIAL, name="Triage assistant"))
        report = GovernanceReport.objects.get()
        self.assertRedirects(resp, reverse("assessment_result", args=[report.pk]))

        # Saved values equal a fresh computation on the same inputs.
        fresh = run_assessment(RISKY_PARTIAL)
        self.assertEqual(report.inputs, RISKY_PARTIAL)
        self.assertEqual(report.risk_tier, fresh["risk_tier"])
        self.assertEqual(report.ensemble_probs, fresh["ensemble_probs"])
        self.assertEqual(report.rf_probs, fresh["rf_probs"])
        self.assertEqual(report.resnet_probs, fresh["resnet_probs"])
        self.assertEqual(report.fired_rules, fresh["fired_rules"])
        self.assertEqual(report.violation_probability, fresh["violation_probability"])
        self.assertEqual(report.shap_drivers, fresh["shap_drivers"])
        self.assertEqual(report.summary_source, "local")
        self.assertTrue(report.summary)

        for url in (reverse("assessment_result", args=[report.pk]), reverse("report_detail", args=[report.pk])):
            html = self.client.get(url).content.decode()
            tier = re.search(r'id="final-tier">([^<]+)<', html).group(1).strip()
            self.assertEqual(tier, report.tier_label)
            self.assertIn(f"{report.violation_probability * 100:.1f}%", html)
            for rule in report.fired_rules:
                self.assertIn(rule["id"], html)
                self.assertIn(rule["article"], html)
            shap_table = html[html.index('id="shap-table"'):]
            shap_table = shap_table[:shap_table.index("</table>")]
            for d in report.shap_drivers:
                self.assertIn(d["label"], shap_table)
                self.assertIn(f"{d['shap']:+.4f}", shap_table)
            for p in report.ensemble_probs:
                self.assertIn(f"{p * 100:.1f}%", html)

    def test_invalid_slider_value_is_rejected(self):
        resp = self.client.post(reverse("assess"), form_data(dict(SAFE, autonomy=150)))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(GovernanceReport.objects.count(), 0)


@override_settings(GROQ_API_KEY="")
class AuthAndPdfTests(TestCase):
    """(d) Registration, admin activation, login and PDF download."""

    def register(self, username="newuser"):
        return self.client.post(reverse("register"), {
            "username": username, "first_name": "New User", "email": f"{username}@example.org",
            "password1": PASSWORD, "password2": PASSWORD}, follow=True)

    def test_registration_creates_inactive_user_who_cannot_log_in(self):
        resp = self.register()
        self.assertContains(resp, "administrator must activate")
        self.assertFalse(User.objects.get(username="newuser").is_active)
        resp = self.client.post(reverse("login"), {"username": "newuser", "password": PASSWORD})
        self.assertContains(resp, "awaiting activation")
        self.assertNotIn("_auth_user_id", self.client.session)

    def test_admin_activation_then_login(self):
        self.register()
        User.objects.create_superuser("admin", "admin@example.org", PASSWORD)
        admin_client = self.client_class()
        admin_client.login(username="admin", password=PASSWORD)
        user = User.objects.get(username="newuser")
        resp = admin_client.post(reverse("admin:auth_user_changelist"),
                                 {"action": "activate_users", "_selected_action": [user.pk]}, follow=True)
        self.assertContains(resp, "1 account(s) activated")
        user.refresh_from_db()
        self.assertTrue(user.is_active)

        resp = self.client.post(reverse("login"), {"username": "newuser", "password": PASSWORD})
        self.assertRedirects(resp, reverse("dashboard"))
        self.assertEqual(int(self.client.session["_auth_user_id"]), user.pk)

    def test_wrong_password_is_refused(self):
        User.objects.create_user("u1", password=PASSWORD)
        resp = self.client.post(reverse("login"), {"username": "u1", "password": "wrong-password"})
        self.assertEqual(resp.status_code, 200)
        self.assertNotIn("_auth_user_id", self.client.session)

    def test_pages_require_login(self):
        for name in ("dashboard", "assess", "report_list"):
            resp = self.client.get(reverse(name))
            self.assertRedirects(resp, f"{reverse('login')}?next={reverse(name)}")
        self.assertEqual(self.client.get(reverse("compliance_rules")).status_code, 200)

    def test_pdf_download(self):
        User.objects.create_user("owner", password=PASSWORD)
        self.client.login(username="owner", password=PASSWORD)
        self.client.post(reverse("assess"), form_data(RISKY, name="Autopilot X"))
        report = GovernanceReport.objects.get()

        detail = self.client.get(reverse("report_detail", args=[report.pk]))
        self.assertContains(detail, reverse("report_pdf", args=[report.pk]))
        self.assertContains(detail, "Download PDF")

        resp = self.client.get(reverse("report_pdf", args=[report.pk]))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp["Content-Type"], "application/pdf")
        self.assertIn("attachment", resp["Content-Disposition"])
        self.assertTrue(resp.content.startswith(b"%PDF-"))
        self.assertGreater(len(resp.content), 2000)

    def test_other_users_cannot_see_report_or_pdf(self):
        User.objects.create_user("owner", password=PASSWORD)
        User.objects.create_user("intruder", password=PASSWORD)
        self.client.login(username="owner", password=PASSWORD)
        self.client.post(reverse("assess"), form_data(SAFE))
        report = GovernanceReport.objects.get()
        other = self.client_class()
        other.login(username="intruder", password=PASSWORD)
        self.assertEqual(other.get(reverse("report_detail", args=[report.pk])).status_code, 404)
        self.assertEqual(other.get(reverse("report_pdf", args=[report.pk])).status_code, 404)

    def test_compliance_rules_page_lists_all_rules(self):
        resp = self.client.get(reverse("compliance_rules"))
        for rule in cfg.RULES:
            self.assertContains(resp, rule["id"])
            self.assertContains(resp, rule["article"])
        self.assertContains(resp, "EUAIA-ART5-PROHIBITED")


class ExplainerFallbackTests(TestCase):
    def setUp(self):
        self.result = run_assessment(RISKY)

    @override_settings(GROQ_API_KEY="")
    def test_no_key_uses_local_summary(self):
        text, source = generate_summary("Sys", RISKY, self.result)
        self.assertEqual(source, "local")
        self.assertIn("UNACCEPTABLE", text.upper())
        self.assertIn("Art. 14", text)

    @override_settings(GROQ_API_KEY="test-key-not-real")
    def test_failed_llm_call_falls_back_to_local(self):
        with mock.patch("langchain_groq.ChatGroq", side_effect=RuntimeError("network down")):
            text, source = generate_summary("Sys", RISKY, self.result)
        self.assertEqual(source, "local")
        self.assertTrue(text)

    @override_settings(GROQ_API_KEY="test-key-not-real", GROQ_MODEL="llama-3.3-70b-versatile")
    def test_llm_summary_used_when_call_succeeds(self):
        fake = mock.MagicMock()
        fake.return_value.invoke.return_value = mock.MagicMock(content="LLM brief.")
        with mock.patch("langchain_groq.ChatGroq", fake):
            text, source = generate_summary("Sys", RISKY, self.result)
        self.assertEqual((text, source), ("LLM brief.", "groq:llama-3.3-70b-versatile"))
        self.assertEqual(fake.call_args.kwargs["api_key"], "test-key-not-real")


class TierLabelTests(TestCase):
    def test_tier_labels(self):
        self.assertEqual(TIER_LABELS, ["Minimal", "Limited", "High", "Unacceptable"])
