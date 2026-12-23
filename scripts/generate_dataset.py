"""Generate the synthetic AI-system risk dataset.

Usage:  python scripts/generate_dataset.py [--rows 5000] [--seed 42]
Output: data/synthetic_ai_systems.csv

How the data is built
---------------------
1. Each system gets a hidden "riskiness" level r in [0, 1]. Real systems tend to be risky (or safe)
   on several dimensions at once, so every input is drawn around r (or around 1 - r for the protective
   inputs: human oversight, transparency, documentation completeness, logging and traceability,
   robustness and security, impact assessment coverage) with independent Gaussian spread.
2. The domain shifts some inputs: Healthcare and Finance handle more sensitive data, Healthcare and
   Autonomous systems have a larger safety impact, Autonomous systems are more autonomous and adaptive,
   Finance systems have more bias exposure.
3. A 0-100 risk score is a weighted sum of the inputs, plus a constant baseline and a domain offset, plus two interaction
   penalties (high autonomy with weak oversight, and very high safety impact), plus Gaussian noise.
4. The score is cut into the four tiers: Minimal <25, Limited 25-50, High 50-75, Unacceptable >=75.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from riskapp.ml.features import DOMAINS, NUMERIC_NAMES, PROTECTIVE, TIER_LABELS, score_to_tier  # noqa: E402

# Weights of each input in the risk score (they sum to 1.0). Protective inputs (human oversight,
# transparency and the four compliance controls) enter the score as (100 - value).
SCORE_WEIGHTS = {
    "autonomy": 0.15,
    "human_oversight": 0.14,              # protective
    "data_sensitivity": 0.08,
    "transparency": 0.07,                 # protective
    "temporal_adaptivity": 0.06,
    "bias_exposure": 0.11,
    "safety_impact": 0.15,
    "documentation_completeness": 0.05,   # protective
    "logging_traceability": 0.05,         # protective
    "robustness_security": 0.08,          # protective
    "impact_assessment_coverage": 0.06,   # protective
}
assert abs(sum(SCORE_WEIGHTS.values()) - 1.0) < 1e-9

DOMAIN_INPUT_SHIFT = {
    "Healthcare": {"data_sensitivity": 15, "safety_impact": 10},
    "Finance": {"data_sensitivity": 15, "bias_exposure": 10},
    "Autonomous": {"autonomy": 15, "safety_impact": 15, "temporal_adaptivity": 10},
}
DOMAIN_SCORE_OFFSET = {"Healthcare": 3.0, "Finance": 1.0, "Autonomous": 4.0}

INPUT_SPREAD = 18.0   # std-dev of each input around the hidden riskiness level
LABEL_NOISE = 4.0     # std-dev of the noise added to the risk score
BASELINE = -6.0       # constant that re-centres the score so the four tiers are reasonably balanced


def risk_score(df, rng=None):
    score = np.full(len(df), BASELINE)
    for name, w in SCORE_WEIGHTS.items():
        v = df[name].to_numpy(dtype=float)
        score += w * ((100 - v) if name in PROTECTIVE else v)
    score += df["domain"].map(DOMAIN_SCORE_OFFSET).to_numpy()
    # Interaction penalties.
    score += np.where((df["autonomy"] >= 70) & (df["human_oversight"] <= 40), 6.0, 0.0)
    score += np.where(df["safety_impact"] >= 80, 5.0, 0.0)
    if rng is not None:
        score += rng.normal(0, LABEL_NOISE, len(df))
    return np.clip(score, 0, 100)


def generate(n_rows, seed):
    rng = np.random.default_rng(seed)
    domain = rng.choice(DOMAINS, size=n_rows)
    r = rng.uniform(0, 1, n_rows)
    data = {"domain": domain}
    for name in NUMERIC_NAMES:
        centre = 100 * ((1 - r) if name in PROTECTIVE else r)
        shift = np.array([DOMAIN_INPUT_SHIFT[d].get(name, 0) for d in domain])
        data[name] = np.clip(np.rint(centre + shift + rng.normal(0, INPUT_SPREAD, n_rows)), 0, 100).astype(int)
    df = pd.DataFrame(data)
    df["risk_score"] = np.round(risk_score(df, rng), 2)
    df["risk_tier"] = score_to_tier(df["risk_score"].to_numpy())
    df["tier_label"] = [TIER_LABELS[t] for t in df["risk_tier"]]
    df.insert(0, "system_id", [f"SYS-{i:05d}" for i in range(1, n_rows + 1)])
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "data" / "synthetic_ai_systems.csv"))
    args = ap.parse_args()

    df = generate(args.rows, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"Wrote {len(df)} rows to {out}")
    print("\nTier distribution:")
    counts = df["tier_label"].value_counts().reindex(TIER_LABELS)
    for label, c in counts.items():
        print(f"  {label:<13}{c:>6}  ({100 * c / len(df):.1f}%)")
    print("\nRows per domain:")
    print(df.groupby("domain")["risk_tier"].agg(["count", "mean"]).rename(columns={"mean": "mean tier"}).round(2))
    print("\nRisk score: mean %.1f, std %.1f, min %.1f, max %.1f"
          % (df.risk_score.mean(), df.risk_score.std(), df.risk_score.min(), df.risk_score.max()))


if __name__ == "__main__":
    main()
