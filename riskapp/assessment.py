"""Runs a complete assessment: ensemble models + SHAP + EU AI Act rules + summary, and saves it."""

from . import compliance_config as cfg
from .explainer import generate_summary
from .ml.features import TIER_LABELS
from .ml.predictor import load_models, predict
from .models import GovernanceReport
from .rules import evaluate_rules


def run_assessment(inputs, prohibited=False):
    """inputs: dict with 'domain' and the 7 numeric fields (0-100). Pure computation, nothing saved."""
    pred = predict(inputs)
    rules = evaluate_rules(inputs)
    final_tier = 3 if prohibited else pred["model_tier"]
    return {
        **pred,
        "risk_tier": final_tier,
        "tier_label": TIER_LABELS[final_tier],
        "prohibited": bool(prohibited),
        "prohibited_rule": cfg.PROHIBITED_PRACTICE if prohibited else None,
        "fired_rules": rules["fired"],
        "rule_logit": rules["logit"],
        "violation_probability": rules["violation_probability"],
    }


def create_report(owner, system_name, inputs, prohibited=False, description=""):
    result = run_assessment(inputs, prohibited)
    summary, source = generate_summary(system_name, inputs, result)
    metrics = load_models()["metrics"]
    return GovernanceReport.objects.create(
        owner=owner,
        system_name=system_name,
        description=description,
        prohibited_practice=bool(prohibited),
        **inputs,
        rf_probs=result["rf_probs"],
        resnet_probs=result["resnet_probs"],
        ensemble_probs=result["ensemble_probs"],
        model_tier=result["model_tier"],
        risk_tier=result["risk_tier"],
        fired_rules=result["fired_rules"],
        rule_logit=result["rule_logit"],
        violation_probability=result["violation_probability"],
        shap_drivers=result["shap_drivers"],
        summary=summary,
        summary_source=source,
        model_info={"trained_at": metrics.get("trained_at"), "versions": metrics.get("versions"),
                    "rule_bias": cfg.BIAS},
    )
