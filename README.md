# Agentic AI Risk Governance

A Django web app that classifies an AI system into an EU AI Act style risk tier (Minimal, Limited, High, Unacceptable), explains the result with SHAP, checks six EU AI Act rules, and saves everything as a governance report with PDF export.

- **Risk classification:** a Random Forest (scikit-learn) and a tabular ResNet (PyTorch). The final tier comes from the average of the two models' probabilities.
- **Explanations:** real SHAP values. The Random Forest uses `TreeExplainer` and the ResNet uses `GradientExplainer`. The top 5 drivers are shown.
- **Compliance:** ten EU AI Act rules (Articles 9, 10, 11, 12, 13, 14, 15, 27 and 72), each with a weight. They give a violation probability of `sigmoid(bias + Σ weights)`. An optional Art. 5 "prohibited practice" box forces the tier to Unacceptable.
- **Summary:** a LangGraph flow that uses a Groq LLM when `GROQ_API_KEY` is set in `.env`. Otherwise, or if the call fails, it writes a local text summary.
- **Accounts:** new users register, and an administrator must activate them before they can log in.

Model results and the rules table are in [RESULTS.md](RESULTS.md).

---

## Setup on Windows 10

You need **Python 3.11 or newer** from <https://www.python.org/downloads/>. During installation, tick **"Add python.exe to PATH"**. The project was tested with Python 3.14.2.

Open **Command Prompt** (`cmd`) in the project folder (the one that contains `manage.py`), then run:

```bat
:: 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

:: 2. Install PyTorch (CPU build, smaller download), then everything else
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

:: 3. Create your settings file
copy .env.example .env
```

Open `.env` in Notepad and set `DJANGO_SECRET_KEY` to any long random string. To use the Groq summary, also paste your key after `GROQ_API_KEY=`. If you leave it empty, the app uses the local summary.

> In **PowerShell**, activate with `.venv\Scripts\Activate.ps1` instead. If scripts are blocked, run
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### Create the data and train the models

The repository already contains a trained set in `ml_models/`. Run these two commands to rebuild it, or after changing the data generator:

```bat
python scripts\generate_dataset.py
python scripts\train_models.py
```

`generate_dataset.py` writes 5,000 rows with 11 inputs to `data\synthetic_ai_systems.csv`. `train_models.py` runs 5-fold cross-validation and saves the models, then prints the accuracy table. It takes 1–3 minutes on a laptop CPU.

If you change the inputs, retrain before starting the server: the saved models must have the same features as the form.

### Create the database and an administrator

```bat
python manage.py migrate
python manage.py createsuperuser
```

### Run the app

```bat
python manage.py runserver
```

Open <http://127.0.0.1:8000/>.

## Using the app

1. **Register:** click *Register* and fill in the form. The account is created inactive.
2. **Activate the account (administrator):** log in at <http://127.0.0.1:8000/admin/> with the superuser. Go to *Users*, tick the new user, choose **"Activate selected accounts"** from the *Action* list, then click *Go*.
3. **Log in** with the activated account.
4. **Risk assessment:** enter the system name and domain. Set the seven *risk dimension* sliders and the four *compliance control* sliders (0–100; a control at 40 or below fires its rule). Tick *Prohibited practice (Art. 5)* if it applies, then click **Assess risk**.
5. The **result page** shows:
   - the final tier
   - the probabilities from the Random Forest, the ResNet and the ensemble
   - the top 5 SHAP drivers
   - every rule that fired, with its article and a plain-language reason quoting your slider values
   - the violation probability
   - the summary
6. **Governance reports** lists the saved reports. Open one and click **Download PDF**.
7. **Compliance rules** shows all rules, their articles, triggers and weights.

Regular users see only their own reports. Staff users see all reports.

## Changing the compliance rules

All thresholds, weights and the bias are in **`riskapp/compliance_config.py`**. Edit a number, save, and restart the server. To add a rule on an existing input, append an entry to `RULES`. To add a new input, add it to `NUMERIC_FEATURES` in `riskapp/ml/features.py`, add a model field and migration, then regenerate the data and retrain. The Compliance Rules page, result pages, reports and PDFs all read from this file. Reports saved earlier keep the rules that fired when they were created.

## Running the tests

```bat
python manage.py test riskapp
```

There are 33 tests, and they take about 35 seconds. They cover:
- A safe system: low autonomy and high oversight give Minimal, with no rules fired.
- Risky systems: they give High or Unacceptable, with exactly the expected rules fired.
- Saved reports: what is saved matches what the result page and the report page show.
- Registration, admin activation, login, access control and PDF download.
- The four compliance-control rules: each fires at 40 and not at 41, and weak controls alone fire exactly those four rules.
- The new inputs appearing in the form, the SHAP drivers, the saved report and the report page, and older reports (saved before the controls existed) still rendering.
- The rule engine edge cases, the Art. 5 override, SHAP additivity and the LLM fallback.

The tests need the trained models in `ml_models/`. They never call the Groq API.

## Project layout

```
manage.py
governance/                 Django settings and root URLs (reads .env)
riskapp/
  compliance_config.py      EU AI Act rules: thresholds, weights, bias  <- edit here
  rules.py                  rule engine (fired rules, reasons, sigmoid)
  ml/features.py            feature names, tiers, encoding (shared by scripts and app)
  ml/resnet.py              tabular ResNet (PyTorch) and its training loop
  ml/predictor.py           loads models, ensemble prediction, SHAP explanations
  assessment.py             runs models + rules + summary and saves the report
  explainer.py              LangGraph / Groq summary with local fallback
  pdf.py                    PDF report (reportlab)
  models.py                 GovernanceReport model
  views.py, urls.py, forms.py, admin.py, templates/, static/
  tests/test_governance.py
scripts/
  generate_dataset.py       synthetic dataset
  train_models.py           5-fold CV, training, saving, accuracy table
data/synthetic_ai_systems.csv
ml_models/                  random_forest.joblib, resnet.pt, shap_background.npy, metrics.json
docs/training_log.txt       console output of the training run reported in RESULTS.md
```

## Troubleshooting

- **"Trained model files missing"**: run the two scripts in *Create the data and train the models*.
- **The summary source says `local` even though you set a key**: check that `.env` is in the same folder as `manage.py` and that the key is valid, then restart the server. Failed Groq calls are logged in the console.
- **`pip install shap` fails**: upgrade pip with `python -m pip install --upgrade pip`, then try again. Wheels for `shap` exist for current Python versions on Windows.

## Note

The models are trained on **synthetic** data. The tool supports AI governance work but does not replace a legal conformity assessment under the EU AI Act.
