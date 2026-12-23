# Results: Agentic AI Risk Governance

All numbers below come from `scripts/train_models.py`, run on 23 Dec 2026 (11-input version), and from the rule engine applied to the generated dataset. They were not tuned or edited by hand. The full console output is in [docs/training_log.txt](docs/training_log.txt). The machine-readable values are in [ml_models/metrics.json](ml_models/metrics.json).

## Dataset

- 5,000 synthetic AI systems, seed 42: Healthcare 1,688, Finance 1,650, Autonomous 1,662.
- 11 inputs on a 0–100 scale:
  - **Risk dimensions:** autonomy, human oversight, data sensitivity, transparency, temporal adaptivity, bias exposure, safety impact.
  - **Compliance controls:** documentation completeness, logging and traceability, robustness and security, impact assessment coverage.
  - Domain is one-hot encoded, giving 14 model features in total.
- The risk score is a weighted sum of the inputs. Protective inputs (human oversight, transparency and the four controls) enter as 100 − value. Then a domain offset, an autonomy-without-oversight penalty, a severe-safety penalty and Gaussian noise (σ = 4) are added.
- Score weights (they sum to 1.0): autonomy 0.15, human oversight 0.14, data sensitivity 0.08, transparency 0.07, temporal adaptivity 0.06, bias exposure 0.11, safety impact 0.15, documentation 0.05, logging 0.05, robustness 0.08, impact assessment 0.06.
- The tiers are cut from the score at 25, 50 and 75:

| Tier | Rows | Share |
|---|---|---|
| Minimal (<25) | 1,252 | 25.0% |
| Limited (25–50) | 1,275 | 25.5% |
| High (50–75) | 1,067 | 21.3% |
| Unacceptable (≥75) | 1,406 | 28.1% |

## Model results

The data was split into 80% for development (4,000 rows) and a stratified 20% held-out test set (1,000 rows). The development set was used for 5-fold stratified cross-validation. The final models were trained on all 4,000 development rows and scored once on the test set.

| Model | 5-fold CV accuracy (mean ± sd) | CV macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|---|
| Random Forest | 0.8977 ± 0.0100 | 0.8946 | 0.8850 | 0.8822 |
| Tabular ResNet | 0.8965 ± 0.0086 | 0.8930 | 0.8840 | 0.8803 |
| Ensemble (mean of probabilities) | 0.9008 ± 0.0077 | 0.8975 | 0.8830 | 0.8794 |

Ensemble confusion matrix on the test set (rows are the true tier, columns the predicted tier):

| | Minimal | Limited | High | Unacceptable |
|---|---|---|---|---|
| Minimal | 231 | 20 | 0 | 0 |
| Limited | 14 | 215 | 26 | 0 |
| High | 0 | 20 | 176 | 17 |
| Unacceptable | 0 | 0 | 20 | 261 |

What this shows:
- In cross-validation the ensemble has the highest mean accuracy and the smallest spread across folds (0.8925 to 0.9137).
- On the held-out test set the three models are within 0.2 points of each other, a difference of 2 systems out of 1,000. The ensemble is not better there, and none of the three can be ranked above the others.
- Every test error is a neighbouring tier. This is expected, because the labels have noise added near the tier cutoffs.
- Test accuracy is about 1.5 points below the CV means.

**Model settings:**
- **Random Forest:** 200 trees, `min_samples_leaf=3`, `max_features="sqrt"`.
- **Tabular ResNet:** input layer of 14 → 128, then 4 residual blocks, each BatchNorm → Linear → ReLU → Dropout(0.15) → Linear with a skip connection. Then BatchNorm → ReLU → Linear → softmax over 4 tiers. Trained with AdamW (lr 1e-3, weight decay 1e-4), a cosine schedule, batch size 128, and up to 120 epochs with early stopping on a 10% validation split. Early stopping ended the final model at 37 epochs.

## Explainability (SHAP)

- **Random Forest:** `shap.TreeExplainer`, which gives exact Tree SHAP on the class probabilities.
- **ResNet:** `shap.GradientExplainer` on the softmax output, using 100 background rows from the training data, 200 samples and a fixed seed, so results are reproducible.
- **Ensemble:** both models are explained for the tier the ensemble predicts. The ensemble SHAP value is the mean of the two models' values, which is valid because Shapley values are linear in the model output. The three domain columns are combined into one feature, giving 12 explained features. The top 5 are shown.

Example assessments (ensemble SHAP values for the predicted tier):

| System (11 inputs in form order) | Tier (ensemble prob.) | Top 3 SHAP drivers | Rules fired | P(violation) |
|---|---|---|---|---|
| Finance; 10, 90, 15, 85, 10, 10, 10 · controls 90, 90, 90, 90 | Minimal (0.9996) | autonomy +0.121, safety impact +0.112, human oversight +0.091 | 0 | 0.076 |
| Autonomous; 90, 20, 85, 25, 75, 80, 90 · controls 20, 15, 25, 10 | Unacceptable (0.9914) | safety impact +0.177, autonomy +0.156, human oversight +0.146 | 10 | 0.999 |
| Healthcare; 55, 50, 60, 50, 40, 45, 55 · controls 50, 50, 50, 50 | Limited (0.591) | safety impact +0.066, bias exposure +0.052, human oversight +0.037 | 0 | 0.076 |
| Same as the first row but controls 20, 15, 25, 10 | Minimal (0.527) | autonomy +0.146, safety impact +0.128, robustness and security −0.107 | 4 (Art. 11, 12, 15, 27) | 0.741 |

A positive value means the feature raises the probability of the predicted tier, and a negative value means it lowers it. The last row shows the two parts working together: the use case is low-risk, so the tier stays Minimal, but with much lower confidence (0.527 instead of 0.9996). SHAP points to weak robustness as the main reason, and the four control rules raise the violation probability to 0.741.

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
| EUAIA-ART11-DOCUMENTATION | Art. 11 | documentation completeness ≤ 40 | 0.80 | 0.154 |
| EUAIA-ART12-LOGGING | Art. 12 | logging and traceability ≤ 40 | 0.85 | 0.161 |
| EUAIA-ART15-ROBUSTNESS | Art. 15 | robustness and security ≤ 40 | 1.00 | 0.182 |
| EUAIA-ART27-RIGHTS-IMPACT | Art. 27 | impact assessment coverage ≤ 40 | 0.90 | 0.168 |
| EUAIA-ART5-PROHIBITED | Art. 5 | "prohibited practice" box ticked | override | tier forced to Unacceptable |

With no rule fired the violation probability is 0.076. With all ten fired it is 0.999.

Rules applied to the 5,000 synthetic systems:

| True tier | Mean rules fired (of 10) | Mean violation probability |
|---|---|---|
| Minimal | 0.09 | 0.084 |
| Limited | 1.24 | 0.250 |
| High | 4.91 | 0.800 |
| Unacceptable | 8.89 | 0.994 |

The violation probability correlates with the risk score at r = 0.917. How often each rule fires: Art. 9 36.9%, Art. 14 26.3%, Art. 10 bias 43.5%, Art. 13 38.5%, Art. 10 data governance 40.0%, Art. 72 42.7%, Art. 11 40.2%, Art. 12 39.8%, Art. 15 40.3%, Art. 27 40.2%.

With ten rules and the bias unchanged at −2.5, the probability saturates sooner: High-tier systems average 0.800 and Unacceptable systems 0.994. To make it rise more gradually, lower the bias in `compliance_config.py`, for example to −3.5.

## Limitations

- The data is synthetic, and the labels come from a known formula plus noise. The accuracy figures therefore show how well the models recover that formula, not how they would perform on real AI systems.
- The rules and their weights are a transparent heuristic based on the cited articles. They are not a legal determination.
- Art. 27 applies to particular deployers: public bodies, providers of public services, and deployers of credit-scoring or life and health insurance pricing systems. Here the rule fires for any system with low impact-assessment coverage.
