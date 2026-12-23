"""EU AI Act compliance rules - the ONE place to change rule thresholds, weights and the bias.

Each rule fires when ALL of its conditions hold. A condition is (input field, operator, threshold),
where the operator is ">=" or "<=" and every input is on a 0-100 scale.

    violation probability = sigmoid( BIAS + sum of the weights of the rules that fired )

BIAS is negative, so a system that fires no rule gets a low probability (sigmoid(-2.5) = 0.076).
To add a rule, append a dict below; the form, Compliance Rules page, reports, PDF and tests pick it up.

`explanation` is shown on the result page, in reports and in the PDF after an automatically
generated sentence that quotes the system's own slider values.
"""

BIAS = -2.5

RULES = [
    {
        "id": "EUAIA-ART9-RISK-MANAGEMENT",
        "article": "Art. 9",
        "title": "Risk management system",
        "conditions": [("safety_impact", ">=", 70)],
        "weight": 1.30,
        "explanation": (
            "A failure could seriously harm health, safety or fundamental rights, so a documented risk "
            "management process covering the whole lifecycle (identify, estimate, mitigate, test) is required."
        ),
    },
    {
        "id": "EUAIA-ART14-HUMAN-OVERSIGHT",
        "article": "Art. 14",
        "title": "Human oversight",
        "conditions": [("autonomy", ">=", 70), ("human_oversight", "<=", 40)],
        "weight": 1.20,
        "explanation": (
            "The system acts largely on its own while humans have little ability to monitor, override or "
            "stop it. Art. 14 requires effective human oversight, including a way to intervene or halt it."
        ),
    },
    {
        "id": "EUAIA-ART10-BIAS",
        "article": "Art. 10",
        "title": "Bias examination of data",
        "conditions": [("bias_exposure", ">=", 60)],
        "weight": 1.05,
        "explanation": (
            "Outputs are likely to affect people unequally. Art. 10(2)(f) requires training, validation and "
            "test data to be examined for possible biases, with measures to detect and correct them."
        ),
    },
    {
        "id": "EUAIA-ART13-TRANSPARENCY",
        "article": "Art. 13",
        "title": "Transparency to deployers",
        "conditions": [("transparency", "<=", 40)],
        "weight": 0.95,
        "explanation": (
            "Users cannot adequately interpret the outputs. Art. 13 requires the system to be transparent "
            "enough to be used correctly, with instructions describing its capabilities and limitations."
        ),
    },
    {
        "id": "EUAIA-ART10-DATA-GOVERNANCE",
        "article": "Art. 10",
        "title": "Data governance",
        "conditions": [("data_sensitivity", ">=", 70)],
        "weight": 0.90,
        "explanation": (
            "Highly sensitive data is processed. Art. 10 requires data governance practices covering "
            "collection, preparation, relevance, representativeness and safeguards for special categories."
        ),
    },
    {
        "id": "EUAIA-ART72-MONITORING",
        "article": "Art. 72",
        "title": "Post-market monitoring",
        "conditions": [("temporal_adaptivity", ">=", 60)],
        "weight": 0.75,
        "explanation": (
            "Behaviour changes after deployment, so performance and compliance can drift. Art. 72 requires a "
            "post-market monitoring system that actively collects and analyses data over the system's lifetime."
        ),
    },
    {
        "id": "EUAIA-ART11-DOCUMENTATION",
        "article": "Art. 11",
        "title": "Technical documentation",
        "conditions": [("documentation_completeness", "<=", 40)],
        "weight": 0.80,
        "explanation": (
            "The technical documentation is incomplete. Art. 11 requires documentation (the elements in "
            "Annex IV) to be drawn up before the system is placed on the market and kept up to date, so that "
            "authorities can assess its compliance."
        ),
    },
    {
        "id": "EUAIA-ART12-LOGGING",
        "article": "Art. 12",
        "title": "Record-keeping (logging)",
        "conditions": [("logging_traceability", "<=", 40)],
        "weight": 0.85,
        "explanation": (
            "Events are not reliably logged, so outcomes cannot be traced. Art. 12 requires high-risk systems "
            "to automatically record events (logs) over their lifetime to ensure traceability of their functioning."
        ),
    },
    {
        "id": "EUAIA-ART15-ROBUSTNESS",
        "article": "Art. 15",
        "title": "Accuracy, robustness and cybersecurity",
        "conditions": [("robustness_security", "<=", 40)],
        "weight": 1.00,
        "explanation": (
            "The system may fail under errors, faults or attacks. Art. 15 requires an appropriate level of "
            "accuracy, robustness and cybersecurity, including resilience against data poisoning, adversarial "
            "examples and attempts to alter its use or performance."
        ),
    },
    {
        "id": "EUAIA-ART27-RIGHTS-IMPACT",
        "article": "Art. 27",
        "title": "Fundamental rights impact assessment",
        "conditions": [("impact_assessment_coverage", "<=", 40)],
        "weight": 0.90,
        "explanation": (
            "The impact on affected people's fundamental rights has not been adequately assessed. Art. 27 "
            "requires deployers that are public bodies or provide public services, and deployers of credit-scoring "
            "or life/health-insurance pricing systems, to carry out this assessment before first use."
        ),
    },
]

# Optional checkbox on the assessment form. When ticked the final tier is forced to Unacceptable,
# whatever the models predict. It does not change the rule-based violation probability above.
PROHIBITED_PRACTICE = {
    "id": "EUAIA-ART5-PROHIBITED",
    "article": "Art. 5",
    "title": "Prohibited AI practice",
    "explanation": (
        "The assessor declared that the system performs a practice prohibited by Art. 5 (for example "
        "manipulative techniques, exploitation of vulnerabilities, social scoring, or untargeted scraping of "
        "facial images). Such systems may not be placed on the EU market, so the tier is set to Unacceptable."
    ),
}
