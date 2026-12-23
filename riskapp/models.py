from django.conf import settings
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.urls import reverse

from .ml.features import DOMAINS, NUMERIC_FEATURES, NUMERIC_NAMES, RISK_DIMENSIONS, TIER_LABELS

SLIDER_HELP = {name: desc for name, _, desc in NUMERIC_FEATURES}


def slider(name, label, null=False):
    # null=True only for inputs added after reports already existed; the form still requires a value.
    return models.PositiveSmallIntegerField(
        label, help_text=SLIDER_HELP[name], null=null,
        validators=[MinValueValidator(0), MaxValueValidator(100)])


class GovernanceReport(models.Model):
    """One risk assessment and everything that was shown to the user for it.

    The result page and the report page both render from this row, so a saved report always matches
    what was on screen.
    """

    TIER_CHOICES = list(enumerate(TIER_LABELS))

    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="reports")
    created_at = models.DateTimeField(auto_now_add=True)

    # ---- inputs ----
    system_name = models.CharField(max_length=150)
    description = models.TextField(blank=True)
    domain = models.CharField(max_length=20, choices=[(d, d) for d in DOMAINS])
    autonomy = slider("autonomy", "Autonomy")
    human_oversight = slider("human_oversight", "Human oversight")
    data_sensitivity = slider("data_sensitivity", "Data sensitivity")
    transparency = slider("transparency", "Transparency")
    temporal_adaptivity = slider("temporal_adaptivity", "Temporal adaptivity")
    bias_exposure = slider("bias_exposure", "Bias exposure")
    safety_impact = slider("safety_impact", "Safety impact")
    # Compliance controls (added in migration 0002; empty on reports saved before they existed).
    documentation_completeness = slider("documentation_completeness", "Documentation completeness", null=True)
    logging_traceability = slider("logging_traceability", "Logging and traceability", null=True)
    robustness_security = slider("robustness_security", "Robustness and security", null=True)
    impact_assessment_coverage = slider("impact_assessment_coverage", "Impact assessment coverage", null=True)
    prohibited_practice = models.BooleanField(
        "Prohibited practice (Art. 5)", default=False,
        help_text="Tick if the system performs a practice prohibited by Art. 5 of the EU AI Act.")

    # ---- model results ----
    rf_probs = models.JSONField(default=list, help_text="Random Forest probability per tier")
    resnet_probs = models.JSONField(default=list, help_text="Tabular ResNet probability per tier")
    ensemble_probs = models.JSONField(default=list, help_text="Mean of the two models' probabilities")
    model_tier = models.PositiveSmallIntegerField(choices=TIER_CHOICES, null=True,
                                                  help_text="Tier predicted by the ensemble")
    risk_tier = models.PositiveSmallIntegerField(choices=TIER_CHOICES, null=True,
                                                 help_text="Final tier (Unacceptable if Art. 5 is ticked)")

    # ---- compliance rules ----
    fired_rules = models.JSONField(default=list)
    rule_logit = models.FloatField(null=True)
    violation_probability = models.FloatField(null=True)

    # ---- explanations ----
    shap_drivers = models.JSONField(default=list, help_text="Top SHAP drivers of the ensemble prediction")
    summary = models.TextField(blank=True)
    summary_source = models.CharField(max_length=40, blank=True, help_text="'groq:<model>' or 'local'")
    model_info = models.JSONField(default=dict, blank=True, help_text="Model versions used for this report")

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.system_name} ({self.tier_label})"

    @property
    def tier_label(self):
        return TIER_LABELS[self.risk_tier] if self.risk_tier is not None else "-"

    @property
    def model_tier_label(self):
        return TIER_LABELS[self.model_tier] if self.model_tier is not None else "-"

    @property
    def tier_css(self):
        return ["minimal", "limited", "high", "unacceptable"][self.risk_tier or 0]

    @property
    def rule_count(self):
        from .compliance_config import RULES
        return len(RULES)

    @property
    def inputs(self):
        return {"domain": self.domain, **{n: getattr(self, n) for n in NUMERIC_NAMES}}

    @property
    def input_rows(self):
        return [(label, getattr(self, name)) for name, label, _ in NUMERIC_FEATURES]

    @property
    def input_groups(self):
        """[(group title, [(label, value), ...]), ...] - value is None on reports saved before an input existed."""
        rows = self.input_rows
        return [("Risk dimensions", rows[:len(RISK_DIMENSIONS)]), ("Compliance controls", rows[len(RISK_DIMENSIONS):])]

    @property
    def prob_rows(self):
        """[(tier label, rf, resnet, ensemble)] for the probability table."""
        return [(TIER_LABELS[i], self.rf_probs[i], self.resnet_probs[i], self.ensemble_probs[i])
                for i in range(len(self.ensemble_probs))]

    def get_absolute_url(self):
        return reverse("report_detail", args=[self.pk])
