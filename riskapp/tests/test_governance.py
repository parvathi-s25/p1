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

GOOD_CONTROLS = dict(documentation_completeness=90, logging_traceability=90, robustness_security=90,
                     impact_assessment_coverage=90)
WEAK_CONTROLS = dict(documentation_completeness=20, logging_traceability=15, robustness_security=25,
                     impact_assessment_coverage=10)
SAFE = dict(domain="Finance", autonomy=10, human_oversight=90, data_sensitivity=15, transparency=85,
            temporal_adaptivity=10, bias_exposure=10, safety_impact=10, **GOOD_CONTROLS)
RISKY = dict(domain="Autonomous", autonomy=90, human_oversight=20, data_sensitivity=85, transparency=25,
             temporal_adaptivity=75, bias_exposure=80, safety_impact=90, **WEAK_CONTROLS)
# Risky on safety and oversight only: exactly the Art. 9 and Art. 14 rules should fire.
RISKY_PARTIAL = dict(domain="Healthcare", autonomy=85, human_oversight=30, data_sensitivity=50, transparency=60,
                     temporal_adaptivity=40, bias_exposure=40, safety_impact=80, documentation_completeness=70,
                     logging_traceability=65, robustness_security=60, impact_assessment_coverage=75)
# Low-risk use case but weak compliance controls: only the four control rules should fire.
WEAK_CONTROLS_ONLY = dict(SAFE, **WEAK_CONTROLS)
ALL_RULE_IDS = [r["id"] for r in cfg.RULES]
CONTROL_RULES = {
    "documentation_completeness": ("EUAIA-ART11-DOCUMENTATION", "Art. 11", 0.80),
    "logging_traceability": ("EUAIA-ART12-LOGGING", "Art. 12", 0.85),
    "robustness_security": ("EUAIA-ART15-ROBUSTNESS", "Art. 15", 1.00),
    "impact_assessment_coverage": ("EUAIA-ART27-RIGHTS-IMPACT", "Art. 27", 0.90),
}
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
                    transparency=40, data_sensitivity=70, temporal_adaptivity=60, documentation_completeness=40,
                    logging_traceability=40, robustness_security=40, impact_assessment_coverage=40)
        self.assertEqual([r["id"] for r in evaluate_rules(edge)["fired"]], ALL_RULE_IDS)
        just_below = dict(SAFE, autonomy=69, human_oversight=41, safety_impact=69, bias_exposure=59,
                          transparency=41, data_sensitivity=69, temporal_adaptivity=59, documentation_completeness=41,
                          logging_traceability=41, robustness_security=41, impact_assessment_coverage=41)
        self.assertEqual(evaluate_rules(just_below)["fired"], [])

    def test_ten_rules_configured(self):
        self.assertEqual(len(cfg.RULES), 10)
        self.assertEqual(len(set(ALL_RULE_IDS)), 10)

    def test_each_control_rule_fires_at_40_or_less(self):
        for field, (rule_id, article, weight) in CONTROL_RULES.items():
            with self.subTest(field=field):
                fired = evaluate_rules(dict(SAFE, **{field: 40}))["fired"]
                self.assertEqual([r["id"] for r in fired], [rule_id])
                self.assertEqual(fired[0]["article"], article)
                self.assertEqual(fired[0]["weight"], weight)
                self.assertIn(f"is 40/100 (at most 40)", fired[0]["reason"])
                self.assertAlmostEqual(evaluate_rules(dict(SAFE, **{field: 40}))["violation_probability"],
                                       sigmoid(cfg.BIAS + weight), places=4)
                self.assertEqual(evaluate_rules(dict(SAFE, **{field: 41}))["fired"], [])
                self.assertEqual(len(evaluate_rules(dict(SAFE, **{field: 0}))["fired"]), 1)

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

    def test_weak_controls_fire_only_the_four_control_rules(self):
        r = run_assessment(WEAK_CONTROLS_ONLY)
        self.assertEqual({f["id"] for f in r["fired_rules"]}, {v[0] for v in CONTROL_RULES.values()})
        expected = sigmoid(cfg.BIAS + sum(v[2] for v in CONTROL_RULES.values()))
        self.assertAlmostEqual(r["violation_probability"], expected, places=4)

    def test_new_inputs_are_explained_by_shap(self):
        r = run_assessment(WEAK_CONTROLS_ONLY)
        self.assertEqual(len(r["shap_all"]), 12)  # 11 inputs + domain
        by_feature = {d["feature"]: d for d in r["shap_all"]}
        for field in CONTROL_RULES:
            self.assertIn(field, by_feature)
            self.assertNotEqual(by_feature[field]["rf_shap"], 0)
        # The weak controls are what moves this otherwise low-risk system, so they rank among the top drivers.
        top = {d["feature"] for d in r["shap_drivers"]}
        self.assertTrue(top & set(CONTROL_RULES), top)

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

    def test_form_shows_all_eleven_sliders(self):
        html = self.client.get(reverse("assess")).content.decode()
        self.assertEqual(html.count('type="range"'), 11)
        self.assertIn("Compliance controls", html)
        for field in CONTROL_RULES:
            self.assertIn(f'name="{field}"', html)

    def test_missing_control_value_is_rejected(self):
        data = form_data(SAFE)
        del data["robustness_security"]
        resp = self.client.post(reverse("assess"), data)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(GovernanceReport.objects.count(), 0)

    def test_new_rules_and_inputs_shown_on_report_and_saved(self):
        self.client.post(reverse("assess"), form_data(WEAK_CONTROLS_ONLY, name="Chatbot"))
        report = GovernanceReport.objects.get()
        self.assertEqual(report.robustness_security, 25)
        self.assertEqual(report.inputs, WEAK_CONTROLS_ONLY)
        html = self.client.get(reverse("report_detail", args=[report.pk])).content.decode()
        for rule_id, article, _ in CONTROL_RULES.values():
            self.assertIn(rule_id, html)
            self.assertIn(article, html)
        self.assertIn("robustness and security is 25/100", html)
        self.assertIn("Compliance controls", html)
        self.assertIn("4 / 10", html)

    def test_report_saved_before_new_inputs_still_renders(self):
        legacy_inputs = {k: v for k, v in SAFE.items() if k not in CONTROL_RULES}
        fresh = run_assessment(SAFE)
        report = GovernanceReport.objects.create(
            owner=self.user, system_name="Legacy", **legacy_inputs, rf_probs=fresh["rf_probs"],
            resnet_probs=fresh["resnet_probs"], ensemble_probs=fresh["ensemble_probs"], model_tier=0,
            risk_tier=0, fired_rules=[], rule_logit=cfg.BIAS, violation_probability=0.0759,
            shap_drivers=fresh["shap_drivers"], summary="old", summary_source="local")
        self.assertIsNone(report.documentation_completeness)
        resp = self.client.get(reverse("report_detail", args=[report.pk]))
        self.assertContains(resp, "Documentation completeness")
        pdf = self.client.get(reverse("report_pdf", args=[report.pk]))
        self.assertTrue(pdf.content.startswith(b"%PDF-"))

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
