# Results: Agentic AI Risk Governance

All numbers below come from `scripts/train_models.py`, run on 23 Dec 2026, and from the rule engine applied to the generated dataset. They were not tuned or edited by hand. The full console output is in [docs/training_log.txt](docs/training_log.txt). The machine-readable values are in [ml_models/metrics.json](ml_models/metrics.json).

## Dataset

- 5,000 synthetic AI systems, seed 42: Healthcare 1,688, Finance 1,650, Autonomous 1,662.
- 7 inputs on a 0–100 scale: autonomy, human oversight, data sensitivity, transparency, temporal adaptivity, bias exposure and safety impact. Domain is one-hot encoded, giving 10 model features in total.
- The risk score is a weighted sum of the inputs, using 100 − value for oversight and transparency. Then a domain offset, an autonomy-without-oversight penalty, a severe-safety penalty and Gaussian noise (σ = 4) are added.
- The tiers are cut from the score at 25, 50 and 75:

| Tier | Rows | Share |
|---|---|---|
| Minimal (<25) | 1,201 | 24.0% |
| Limited (25–50) | 1,303 | 26.1% |
| High (50–75) | 1,078 | 21.6% |
| Unacceptable (≥75) | 1,418 | 28.4% |

## Model results

The data was split into 80% for development (4,000 rows) and a stratified 20% held-out test set (1,000 rows). The development set was used for 5-fold stratified cross-validation. The final models were trained on all 4,000 development rows and scored once on the test set.

| Model | 5-fold CV accuracy (mean ± sd) | CV macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|---|
| Random Forest | 0.9015 ± 0.0169 | 0.8989 | 0.8700 | 0.8668 |
| Tabular ResNet | 0.9025 ± 0.0131 | 0.8998 | 0.8740 | 0.8714 |
| **Ensemble (mean of probabilities)** | **0.9092 ± 0.0116** | **0.9068** | **0.8780** | **0.8751** |

Ensemble confusion matrix on the test set (rows are the true tier, columns the predicted tier):

| | Minimal | Limited | High | Unacceptable |
|---|---|---|---|---|
| Minimal | 213 | 27 | 0 | 0 |
| Limited | 20 | 227 | 13 | 0 |
| High | 0 | 27 | 174 | 15 |
| Unacceptable | 0 | 0 | 20 | 264 |

What this shows:
- The ensemble is the most accurate in both evaluations, but only slightly. Its lead over either model (about 0.4–0.8 points) is smaller than the fold-to-fold standard deviation.
- Every test error is a neighbouring tier. This is expected, because the labels have noise added near the tier cutoffs.
- Test accuracy is about 3 points below the CV mean for all three models. The ensemble's CV folds ranged from 0.891 to 0.925, so its held-out score of 0.878 sits slightly below its weakest fold. The held-out split seems somewhat harder than the average fold, so report the test figures as the conservative estimate.

**Model settings:**
- **Random Forest:** 200 trees, `min_samples_leaf=3`, `max_features="sqrt"`.
- **Tabular ResNet:** input layer of 10 → 128, then 4 residual blocks, each BatchNorm → Linear → ReLU → Dropout(0.15) → Linear with a skip connection. Then BatchNorm → ReLU → Linear → softmax over 4 tiers. Trained with AdamW (lr 1e-3, weight decay 1e-4), a cosine schedule, batch size 128, and up to 120 epochs with early stopping on a 10% validation split. The final model ran 90 epochs.

## Explainability (SHAP)

- **Random Forest:** `shap.TreeExplainer`, which gives exact Tree SHAP on the class probabilities.
- **ResNet:** `shap.GradientExplainer` on the softmax output, using 100 background rows from the training data, 200 samples and a fixed seed, so results are reproducible.
- **Ensemble:** both models are explained for the tier the ensemble predicts. The ensemble SHAP value is the mean of the two models' values, which is valid because Shapley values are linear in the model output. The three domain columns are combined into one feature.
- **Check:** for the Random Forest, the base value plus the sum of the SHAP values reproduces the predicted probability to within 0.0002 in the examples below.

Example assessments (ensemble SHAP values for the predicted tier):

| System | Tier (ensemble prob.) | Top 3 drivers |
|---|---|---|
| Finance; autonomy 10, oversight 90, sensitivity 15, transparency 85, adaptivity 10, bias 10, safety 10 | Minimal (0.999) | safety impact +0.202, autonomy +0.167, human oversight +0.120 |
| Autonomous; 90 / 20 / 85 / 25 / 75 / 80 / 90 | Unacceptable (0.995) | safety impact +0.225, autonomy +0.162, human oversight +0.134 |
| Healthcare; 55 / 50 / 60 / 50 / 40 / 45 / 55 | Limited (0.680) | safety impact +0.108, temporal adaptivity +0.081, human oversight +0.079 |

A positive value means the feature raises the probability of the predicted tier. In the Minimal example, low safety impact (10) is what makes Minimal likely.

## EU AI Act compliance rules

Violation probability = sigmoid(bias + Σ weights of fired rules), with bias = −2.5. Thresholds are inclusive. All values are set in `riskapp/compliance_config.py`.

| Rule | Article | Trigger | Weight | P(violation) if only this rule fires |
|---|---|---|---|---|
| EUAIA-ART9-RISK-MANAGEMENT | Art. 9 | safety impact ≥ 70 | 1.30 | 0.231 |
| EUAIA-ART14-HUMAN-OVERSIGHT | Art. 14 | autonomy ≥ 70 AND human oversight ≤ 40 | 1.20 | 0.214 |
| EUAIA-ART10-BIAS | Art. 10 | bias exposure ≥ 60 | 1.05 | 0.190 |
| EUAIA-ART13-TRANSPARENCY | Art. 13 | transparency ≤ 40 | 0.95 | 0.175 |
| EUAIA-ART10-DATA-GOVERNANCE | Art. 10 | data sensitivity ≥ 70 | 0.90 | 0.168 |
| EUAIA-ART72-MONITORING | Art. 72 | temporal adaptivity ≥ 60 | 0.75 | 0.148 |
| EUAIA-ART5-PROHIBITED | Art. 5 | "prohibited practice" box ticked | override | tier forced to Unacceptable |

With no rule fired the violation probability is 0.076. With all six fired it is 0.975.

Rules applied to the 5,000 synthetic systems:

| True tier | Mean rules fired | Mean violation probability |
|---|---|---|
| Minimal | 0.05 | 0.080 |
| Limited | 0.68 | 0.163 |
| High | 2.72 | 0.534 |
| Unacceptable | 5.30 | 0.929 |

The violation probability correlates with the risk score at r = 0.924. How often each rule fires: Art. 9 36.9%, Art. 14 26.3%, Art. 10 bias 43.5%, Art. 13 38.5%, Art. 10 data governance 40.0%, Art. 72 42.7%.

## Limitations

- The data is synthetic, and the labels come from a known formula plus noise. The accuracy figures therefore show how well the models recover that formula, not how they would perform on real AI systems.
- The rules and their weights are a transparent heuristic based on the cited articles. They are not a legal determination.
