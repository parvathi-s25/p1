r"""Plain-language summary of an assessment.

A small LangGraph graph with two nodes:

    local_summary  ->  (GROQ_API_KEY set?)  ->  groq_summary  ->  END
                                          \->  END

* local_summary always runs and writes a deterministic text summary built from the results.
* groq_summary asks a Groq-hosted LLM to rewrite the facts as a short governance brief. If the key is
  missing, the package is not installed, or the call fails or times out, the local summary is kept.

The API key is read from the .env file (GROQ_API_KEY) through Django settings; it is never hardcoded.
"""

import logging
from typing import TypedDict

from django.conf import settings

from .ml.features import FEATURE_LABELS, TIER_LABELS

log = logging.getLogger(__name__)


class SummaryState(TypedDict, total=False):
    system_name: str
    inputs: dict
    result: dict
    summary: str
    source: str


# ---------------------------------------------------------------- local summary
def local_summary_text(system_name, inputs, result):
    tier = result["tier_label"]
    conf = max(result["ensemble_probs"])
    lines = []
    if result.get("prohibited"):
        lines.append(
            f"{system_name} ({inputs['domain']}) is classified as UNACCEPTABLE because the assessor declared an "
            f"Art. 5 prohibited practice. Without that declaration the models would have predicted "
            f"{TIER_LABELS[result['model_tier']]} ({conf:.0%} ensemble probability)."
        )
    else:
        agree = "agree" if result["rf_tier"] == result["resnet_tier"] else "disagree"
        lines.append(
            f"{system_name} ({inputs['domain']}) is classified as {tier.upper()} risk with {conf:.0%} ensemble "
            f"probability. The Random Forest and the ResNet {agree} "
            f"({TIER_LABELS[result['rf_tier']]} vs {TIER_LABELS[result['resnet_tier']]})."
        )
    drivers = result["shap_drivers"][:3]
    if drivers:
        tier_name = result["explained_tier_label"]
        parts = [f"{d['label'].lower()} = {d['value']} ({d['direction']} the {tier_name} probability by "
                 f"{abs(d['shap']):.3f})" for d in drivers]
        lines.append(f"The strongest SHAP drivers for the {result['explained_tier_label']} prediction are "
                     + "; ".join(parts) + ".")
    fired = result["fired_rules"]
    if fired:
        lines.append(
            f"{len(fired)} EU AI Act rule(s) fired: "
            + ", ".join(f"{r['article']} {r['title'].lower()}" for r in fired)
            + f". Estimated compliance-violation probability: {result['violation_probability']:.1%}."
        )
        lines.append("Recommended actions: " + " ".join(
            f"({i}) {ACTIONS.get(r['id'], 'Address the obligations of ' + r['article'] + '.')}"
            for i, r in enumerate(fired, 1)))
    else:
        lines.append(
            f"No EU AI Act rule fired; estimated compliance-violation probability is "
            f"{result['violation_probability']:.1%}. Keep documentation and periodic reviews up to date."
        )
    return " ".join(lines)


ACTIONS = {
    "EUAIA-ART9-RISK-MANAGEMENT": "Set up and document a lifecycle risk management process with testing against defined metrics.",
    "EUAIA-ART14-HUMAN-OVERSIGHT": "Add human-in-the-loop review, override and a stop mechanism for autonomous decisions.",
    "EUAIA-ART10-BIAS": "Audit training and test data for bias and monitor outcome disparities across groups.",
    "EUAIA-ART13-TRANSPARENCY": "Provide instructions for use and explanations that let deployers interpret outputs.",
    "EUAIA-ART10-DATA-GOVERNANCE": "Document data provenance, quality checks and safeguards for sensitive data.",
    "EUAIA-ART72-MONITORING": "Put a post-market monitoring plan in place to detect drift after deployment.",
    "EUAIA-ART11-DOCUMENTATION": "Complete the Annex IV technical documentation and keep it under version control.",
    "EUAIA-ART12-LOGGING": "Enable automatic, tamper-evident event logging with a defined retention period.",
    "EUAIA-ART15-ROBUSTNESS": "Run robustness and adversarial testing and add security controls against model attacks.",
    "EUAIA-ART27-RIGHTS-IMPACT": "Carry out and document a fundamental rights impact assessment before deployment.",
}


def _local_node(state: SummaryState) -> SummaryState:
    return {"summary": local_summary_text(state["system_name"], state["inputs"], state["result"]), "source": "local"}


# ---------------------------------------------------------------- Groq summary
def _facts(state):
    r, x = state["result"], state["inputs"]
    return {
        "system": state["system_name"], "domain": x["domain"],
        "inputs_0_100": {FEATURE_LABELS[k]: v for k, v in x.items() if k != "domain"},
        "final_tier": r["tier_label"], "prohibited_practice_declared": r.get("prohibited", False),
        "ensemble_probabilities": dict(zip(TIER_LABELS, r["ensemble_probs"])),
        "top_shap_drivers": [{"feature": d["label"], "value": d["value"], "shap": d["shap"]} for d in r["shap_drivers"]],
        "fired_rules": [{"id": f["id"], "article": f["article"], "trigger": f["trigger"]} for f in r["fired_rules"]],
        "violation_probability": r["violation_probability"],
    }


def _groq_node(state: SummaryState) -> SummaryState:
    try:
        from langchain_groq import ChatGroq

        llm = ChatGroq(model=settings.GROQ_MODEL, api_key=settings.GROQ_API_KEY,
                       timeout=settings.GROQ_TIMEOUT_SECONDS, max_retries=1, temperature=0.2)
        prompt = (
            "You are an AI governance analyst. Using ONLY the facts below, write a concise summary "
            "(at most 150 words, plain prose, no headings) of this AI system's EU AI Act risk assessment: "
            "the tier and how confident the models are, the main SHAP drivers, each fired rule with its "
            "article, and concrete next steps. Do not invent numbers.\n\nFacts (JSON):\n" + str(_facts(state))
        )
        text = (llm.invoke(prompt).content or "").strip()
        if text:
            return {"summary": text, "source": f"groq:{settings.GROQ_MODEL}"[:40]}
    except Exception as exc:  # missing package, network error, invalid key, timeout...
        log.warning("Groq summary failed, using local summary: %s", exc)
    return {}  # keep the local summary


def _route(state: SummaryState) -> str:
    return "groq_summary" if settings.GROQ_API_KEY else "end"


def _build_graph():
    try:
        from langgraph.graph import END, StateGraph
    except Exception as exc:  # langgraph not installed: run the same steps without it
        log.info("LangGraph unavailable (%s); running summary steps directly", exc)
        return None
    g = StateGraph(SummaryState)
    g.add_node("local_summary", _local_node)
    g.add_node("groq_summary", _groq_node)
    g.set_entry_point("local_summary")
    g.add_conditional_edges("local_summary", _route, {"groq_summary": "groq_summary", "end": END})
    g.add_edge("groq_summary", END)
    return g.compile()


_graph = None


def generate_summary(system_name, inputs, result):
    """Returns (summary text, source) where source is 'local' or 'groq:<model>'."""
    global _graph
    state = {"system_name": system_name, "inputs": inputs, "result": result}
    try:
        if _graph is None:
            _graph = _build_graph() or False
        if _graph:
            out = _graph.invoke(state)
        else:
            out = {**state, **_local_node(state)}
            if _route(out) == "groq_summary":
                out.update(_groq_node(out))
        return out["summary"], out["source"]
    except Exception as exc:
        log.warning("Summary graph failed, using local summary: %s", exc)
        return local_summary_text(system_name, inputs, result), "local"
