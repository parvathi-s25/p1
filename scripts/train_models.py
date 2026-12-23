"""Train the Random Forest and the tabular ResNet, evaluate them and save them for the web app.

Usage:  python scripts/train_models.py
Needs:  data/synthetic_ai_systems.csv  (run scripts/generate_dataset.py first)
Writes: ml_models/random_forest.joblib, ml_models/resnet.pt, ml_models/shap_background.npy,
        ml_models/metrics.json

Evaluation protocol
-------------------
* 20% of the rows (stratified by tier) are held out as a test set and never used for training.
* On the remaining 80%, 5-fold stratified cross-validation: in every fold the Random Forest and the
  ResNet are trained on 4 folds and scored on the 5th. The ensemble is the average of their
  probabilities.
* The final models are trained on the full 80% and scored once on the held-out 20%.
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from riskapp.ml.features import MODEL_COLUMNS, TIER_LABELS, encode  # noqa: E402
from riskapp.ml.resnet import resnet_predict_proba, train_resnet  # noqa: E402

SEED = 42
RF_PARAMS = dict(n_estimators=200, min_samples_leaf=3, max_features="sqrt", n_jobs=-1, random_state=SEED)
RESNET_ARCH = dict(width=128, n_blocks=4, dropout=0.15)
RESNET_TRAIN = dict(epochs=120, batch_size=128, lr=1e-3, weight_decay=1e-4, patience=20)
VAL_FRACTION = 0.1  # part of each training set used only for ResNet early stopping
OUT_DIR = ROOT / "ml_models"


def fit_resnet(X, y, seed):
    """Train the ResNet with a small validation split for early stopping."""
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=VAL_FRACTION, stratify=y, random_state=seed)
    return train_resnet(X_tr, y_tr, X_val, y_val, seed=seed, **RESNET_TRAIN, **RESNET_ARCH)


def scores(y_true, proba):
    pred = proba.argmax(axis=1)
    return {"accuracy": accuracy_score(y_true, pred), "macro_f1": f1_score(y_true, pred, average="macro")}


def main():
    torch.set_num_threads(max(1, torch.get_num_threads()))
    csv = ROOT / "data" / "synthetic_ai_systems.csv"
    if not csv.exists():
        sys.exit("data/synthetic_ai_systems.csv not found - run scripts/generate_dataset.py first.")
    df = pd.read_csv(csv)
    X = encode(df.to_dict("records"))
    y = df["risk_tier"].to_numpy()

    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"Dataset: {len(df)} rows | development {len(X_dev)} | held-out test {len(X_test)}")
    print(f"Features ({len(MODEL_COLUMNS)}): {', '.join(MODEL_COLUMNS)}\n")

    # ---------- 5-fold cross-validation ----------
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv = {"rf": [], "resnet": [], "ensemble": []}
    t0 = time.time()
    for fold, (tr, va) in enumerate(skf.split(X_dev, y_dev), start=1):
        rf = RandomForestClassifier(**RF_PARAMS).fit(X_dev[tr], y_dev[tr])
        p_rf = rf.predict_proba(X_dev[va])
        net, scaler, _ = fit_resnet(X_dev[tr], y_dev[tr], seed=SEED + fold)
        p_nn = resnet_predict_proba(net, scaler, X_dev[va])
        p_en = (p_rf + p_nn) / 2
        for key, p in (("rf", p_rf), ("resnet", p_nn), ("ensemble", p_en)):
            cv[key].append(scores(y_dev[va], p))
        print(f"Fold {fold}: RF {cv['rf'][-1]['accuracy']:.4f} | ResNet {cv['resnet'][-1]['accuracy']:.4f}"
              f" | Ensemble {cv['ensemble'][-1]['accuracy']:.4f}")
    print(f"Cross-validation took {time.time() - t0:.0f}s\n")

    # ---------- final models on all development data, scored on the held-out test set ----------
    rf = RandomForestClassifier(**RF_PARAMS).fit(X_dev, y_dev)
    net, scaler, history = fit_resnet(X_dev, y_dev, seed=SEED)
    p_rf = rf.predict_proba(X_test)
    p_nn = resnet_predict_proba(net, scaler, X_test)
    p_en = (p_rf + p_nn) / 2
    test = {"rf": scores(y_test, p_rf), "resnet": scores(y_test, p_nn), "ensemble": scores(y_test, p_en)}
    cm = confusion_matrix(y_test, p_en.argmax(axis=1)).tolist()

    names = {"rf": "Random Forest", "resnet": "Tabular ResNet", "ensemble": "Ensemble (mean prob.)"}
    rows = []
    for key in ("rf", "resnet", "ensemble"):
        accs = [f["accuracy"] for f in cv[key]]
        f1s = [f["macro_f1"] for f in cv[key]]
        rows.append({
            "model": names[key],
            "cv_accuracy_mean": float(np.mean(accs)), "cv_accuracy_std": float(np.std(accs)),
            "cv_macro_f1_mean": float(np.mean(f1s)),
            "test_accuracy": float(test[key]["accuracy"]), "test_macro_f1": float(test[key]["macro_f1"]),
        })

    print(f"{'Model':<24}{'5-fold CV accuracy':>22}{'CV macro-F1':>13}{'Test accuracy':>15}{'Test macro-F1':>15}")
    print("-" * 89)
    for r in rows:
        cv_txt = f"{r['cv_accuracy_mean']:.4f} +/- {r['cv_accuracy_std']:.4f}"
        print(f"{r['model']:<24}{cv_txt:>22}{r['cv_macro_f1_mean']:>13.4f}{r['test_accuracy']:>15.4f}{r['test_macro_f1']:>15.4f}")
    print("\nEnsemble confusion matrix on the test set (rows = true tier, columns = predicted tier):")
    print("              " + "".join(f"{t[:6]:>8}" for t in TIER_LABELS))
    for label, row in zip(TIER_LABELS, cm):
        print(f"  {label:<12}" + "".join(f"{v:>8}" for v in row))

    # ---------- save ----------
    OUT_DIR.mkdir(exist_ok=True)
    joblib.dump(rf, OUT_DIR / "random_forest.joblib", compress=3)
    torch.save({"state_dict": net.state_dict(), "config": net.config,
                "scaler_mean": scaler.mean, "scaler_std": scaler.std}, OUT_DIR / "resnet.pt")
    rng = np.random.default_rng(SEED)
    background = X_dev[rng.choice(len(X_dev), size=100, replace=False)]
    np.save(OUT_DIR / "shap_background.npy", background)
    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_rows": int(len(df)), "dev_rows": int(len(X_dev)), "test_rows": int(len(X_test)),
        "features": MODEL_COLUMNS, "tiers": TIER_LABELS,
        "rf_params": {k: v for k, v in RF_PARAMS.items() if k != "n_jobs"},
        "resnet_arch": RESNET_ARCH, "resnet_train": RESNET_TRAIN,
        "resnet_final_epochs_run": len(history),
        "results": rows, "ensemble_test_confusion_matrix": cm,
        "versions": {"scikit-learn": sklearn.__version__, "torch": torch.__version__},
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved models and metrics to {OUT_DIR}")


if __name__ == "__main__":
    main()
