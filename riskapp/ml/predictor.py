"""Loads the trained models once and runs ensemble prediction + SHAP explanations.

Explanations
------------
* Random Forest: shap.TreeExplainer (exact Tree SHAP on the predicted probabilities).
* ResNet: shap.GradientExplainer (expected gradients) on the softmax output, with 100 training rows as
  background. A fixed random seed makes it deterministic, so a saved report can be reproduced.
* Both are explained for the tier that the ensemble predicts. Since the ensemble probability is the
  mean of the two models' probabilities, and Shapley values are linear in the model output, the
  ensemble SHAP value of a feature is the mean of the two models' SHAP values.
* The three one-hot domain columns are added together into one "Application domain" driver.
"""

import json
import threading
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import torch

from .features import DOMAIN_COLUMNS, DOMAINS, FEATURE_LABELS, MODEL_COLUMNS, NUMERIC_NAMES, TIER_LABELS, encode
from .resnet import SoftmaxWrapper, Standardizer, TabularResNet, resnet_predict_proba

MODEL_DIR = Path(__file__).resolve().parents[2] / "ml_models"
SHAP_SEED = 0
SHAP_SAMPLES = 200
TOP_K = 5

_lock = threading.Lock()  # GradientExplainer and torch modules are not guaranteed thread-safe


class ModelsMissing(RuntimeError):
    pass


@lru_cache(maxsize=1)
def load_models():
    import shap  # imported lazily: it is slow to import

    files = ["random_forest.joblib", "resnet.pt", "shap_background.npy", "metrics.json"]
    missing = [f for f in files if not (MODEL_DIR / f).exists()]
    if missing:
        raise ModelsMissing(
            f"Trained model files missing in {MODEL_DIR}: {', '.join(missing)}. "
            "Run: python scripts/generate_dataset.py  then  python scripts/train_models.py"
        )
    rf = joblib.load(MODEL_DIR / "random_forest.joblib")
    ckpt = torch.load(MODEL_DIR / "resnet.pt", weights_only=False)
    net = TabularResNet(**ckpt["config"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    scaler = Standardizer(ckpt["scaler_mean"], ckpt["scaler_std"])
    background = np.load(MODEL_DIR / "shap_background.npy")
    metrics = json.loads((MODEL_DIR / "metrics.json").read_text())

    tree_explainer = shap.TreeExplainer(rf)
    soft = SoftmaxWrapper(net).eval()
    grad_explainer = shap.GradientExplainer(soft, torch.from_numpy(scaler.transform(background)))
    return {"rf": rf, "net": net, "scaler": scaler, "tree_explainer": tree_explainer,
            "grad_explainer": grad_explainer, "metrics": metrics}


def _class_slice(values, k):
    """SHAP returns either a list (one array per class) or an array (n, features, classes)."""
    if isinstance(values, list):
        return np.asarray(values[k])[0]
    return np.asarray(values)[0, :, k]


def _group_domain(vec):
    """Collapse the 3 one-hot domain columns into one value -> dict keyed by display feature."""
    out = {name: float(vec[i]) for i, name in enumerate(NUMERIC_NAMES)}
    out["domain"] = float(sum(vec[MODEL_COLUMNS.index(c)] for c in DOMAIN_COLUMNS))
    return out


def predict(inputs):
    """inputs: dict with 'domain' and the 7 numeric fields. Returns probabilities, tiers and SHAP drivers."""
    m = load_models()
    X = encode([inputs])
    with _lock:
        p_rf = m["rf"].predict_proba(X)[0]
        p_nn = resnet_predict_proba(m["net"], m["scaler"], X)[0]
        p_en = (p_rf + p_nn) / 2
        tier = int(np.argmax(p_en))

        rf_shap = _class_slice(m["tree_explainer"].shap_values(X), tier)
        torch.manual_seed(SHAP_SEED)
        nn_vals = m["grad_explainer"].shap_values(
            torch.from_numpy(m["scaler"].transform(X)), nsamples=SHAP_SAMPLES, rseed=SHAP_SEED)
        nn_shap = _class_slice(nn_vals, tier)

    rf_g, nn_g = _group_domain(rf_shap), _group_domain(nn_shap)
    drivers = []
    for feat in NUMERIC_NAMES + ["domain"]:
        combined = (rf_g[feat] + nn_g[feat]) / 2
        drivers.append({
            "feature": feat,
            "label": FEATURE_LABELS[feat],
            "value": inputs[feat] if feat == "domain" else int(inputs[feat]),
            "rf_shap": round(rf_g[feat], 4),
            "resnet_shap": round(nn_g[feat], 4),
            "shap": round(combined, 4),
            "direction": "raises" if combined > 0 else "lowers",
        })
    drivers.sort(key=lambda d: abs(d["shap"]), reverse=True)

    r4 = lambda a: [round(float(v), 4) for v in a]  # noqa: E731
    return {
        "rf_probs": r4(p_rf), "resnet_probs": r4(p_nn), "ensemble_probs": r4(p_en),
        "rf_tier": int(np.argmax(p_rf)), "resnet_tier": int(np.argmax(p_nn)),
        "model_tier": tier, "explained_tier_label": TIER_LABELS[tier],
        "shap_drivers": drivers[:TOP_K], "shap_all": drivers,
    }


def model_metrics():
    try:
        return load_models()["metrics"]
    except ModelsMissing:
        return None


__all__ = ["predict", "load_models", "model_metrics", "ModelsMissing", "DOMAINS", "TIER_LABELS"]
