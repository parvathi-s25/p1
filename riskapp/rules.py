"""Evaluates the EU AI Act rules defined in compliance_config.py."""

import math
import operator

from . import compliance_config as cfg
from .ml.features import FEATURE_LABELS

OPS = {">=": operator.ge, "<=": operator.le}
OP_WORDS = {">=": "at least", "<=": "at most"}


def condition_text(conditions):
    """e.g. 'Autonomy >= 70 AND Human oversight <= 40'"""
    return " AND ".join(f"{FEATURE_LABELS[f]} {op} {t}" for f, op, t in conditions)


def reason_text(rule, inputs):
    """Plain-language reason quoting the system's slider values."""
    parts = [f"{FEATURE_LABELS[f].lower()} is {inputs[f]}/100 ({OP_WORDS[op]} {t})" for f, op, t in rule["conditions"]]
    sentence = " and ".join(parts)
    return f"Fired because {sentence}. {rule['explanation']}"


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def evaluate_rules(inputs):
    """Returns {'fired': [...], 'logit': float, 'violation_probability': float}."""
    fired = []
    for rule in cfg.RULES:
        if all(OPS[op](float(inputs[f]), t) for f, op, t in rule["conditions"]):
            fired.append({
                "id": rule["id"],
                "article": rule["article"],
                "title": rule["title"],
                "trigger": condition_text(rule["conditions"]),
                "weight": rule["weight"],
                "values": {f: inputs[f] for f, _, _ in rule["conditions"]},
                "reason": reason_text(rule, inputs),
            })
    logit = cfg.BIAS + sum(r["weight"] for r in fired)
    return {"fired": fired, "logit": round(logit, 4), "violation_probability": round(sigmoid(logit), 4)}


def rules_table():
    """All configured rules, for the Compliance Rules page."""
    return [
        {**r, "trigger": condition_text(r["conditions"]),
         "prob_alone": round(sigmoid(cfg.BIAS + r["weight"]), 3)}
        for r in cfg.RULES
    ]
