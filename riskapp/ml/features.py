"""Shared feature definitions used by the data generator, the training script and the web app.

Keeping them in one place guarantees that the model sees features in exactly the same
order at training time and at prediction time.
"""

import numpy as np

DOMAINS = ["Healthcare", "Finance", "Autonomous"]

# (field name, human label, short description) - every numeric input is on a 0-100 scale.
NUMERIC_FEATURES = [
    ("autonomy", "Autonomy", "How far the system acts without a human approving each decision."),
    ("human_oversight", "Human oversight", "How effectively humans can monitor, intervene in and stop the system."),
    ("data_sensitivity", "Data sensitivity", "How sensitive the processed data is (health, financial, biometric...)."),
    ("transparency", "Transparency", "How well the system's logic and outputs can be explained to users."),
    ("temporal_adaptivity", "Temporal adaptivity", "How much the system changes its behaviour after deployment (online learning, drift)."),
    ("bias_exposure", "Bias exposure", "Risk that outputs discriminate against protected groups."),
    ("safety_impact", "Safety impact", "Severity of harm to health, safety or fundamental rights if the system fails."),
    # Compliance controls: higher = better (protective), like human oversight and transparency.
    ("documentation_completeness", "Documentation completeness",
     "How complete and up to date the technical documentation is (design, data, testing, limitations)."),
    ("logging_traceability", "Logging and traceability",
     "How well events and decisions are automatically logged so outcomes can be traced afterwards."),
    ("robustness_security", "Robustness and security",
     "Resilience to errors, faults, adversarial inputs and cyber-attacks."),
    ("impact_assessment_coverage", "Impact assessment coverage",
     "How fully the impact on fundamental rights of affected people has been assessed before deployment."),
]
# The first group is shown as "Risk dimensions", the second as "Compliance controls" on the form.
RISK_DIMENSIONS = [f[0] for f in NUMERIC_FEATURES[:7]]
COMPLIANCE_CONTROLS = [f[0] for f in NUMERIC_FEATURES[7:]]
# Inputs where a HIGHER value means LOWER risk.
PROTECTIVE = {"human_oversight", "transparency", *COMPLIANCE_CONTROLS}
NUMERIC_NAMES = [f[0] for f in NUMERIC_FEATURES]
FEATURE_LABELS = {f[0]: f[1] for f in NUMERIC_FEATURES}
FEATURE_LABELS["domain"] = "Application domain"

# Model input columns: 11 numeric inputs followed by a one-hot encoding of the domain.
DOMAIN_COLUMNS = [f"domain_{d}" for d in DOMAINS]
MODEL_COLUMNS = NUMERIC_NAMES + DOMAIN_COLUMNS

# Risk tiers on a 0-100 risk score: Minimal <25, Limited 25-50, High 50-75, Unacceptable >=75.
TIER_LABELS = ["Minimal", "Limited", "High", "Unacceptable"]
TIER_CUTOFFS = [25, 50, 75]


def score_to_tier(score):
    """Map a 0-100 risk score (scalar or array) to tier 0-3."""
    return np.digitize(score, TIER_CUTOFFS)


def encode(rows):
    """Turn a list of dicts (domain + 11 inputs) into the model input matrix (n x 14)."""
    X = np.zeros((len(rows), len(MODEL_COLUMNS)), dtype=np.float32)
    for i, r in enumerate(rows):
        for j, name in enumerate(NUMERIC_NAMES):
            X[i, j] = float(r[name])
        if r["domain"] not in DOMAINS:
            raise ValueError(f"Unknown domain {r['domain']!r}")
        X[i, len(NUMERIC_NAMES) + DOMAINS.index(r["domain"])] = 1.0
    return X
