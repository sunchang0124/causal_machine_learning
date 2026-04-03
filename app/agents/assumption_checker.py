"""Assumption Checker Agent: Validates causal inference assumptions."""

import pandas as pd
import numpy as np
import json
from app.utils.llm import call_llm
from app.utils.causal_engine import compute_covariate_balance

SYSTEM_PROMPT = """You are a biostatistician specializing in causal inference assumption validation.

Your job is to evaluate whether the key assumptions for causal inference hold:

1. **Unconfoundedness (No unmeasured confounders)**:
   - Are all important confounders measured?
   - What unmeasured confounders might exist?
   - How sensitive are results to unmeasured confounding?

2. **Positivity (Overlap)**:
   - Is there sufficient overlap between treatment groups?
   - Are there subgroups where only one treatment is observed?
   - Check propensity score distributions

3. **Consistency (Well-defined treatment)**:
   - Is the treatment well-defined?
   - Are there versions of treatment (different doses)?

4. **No interference (SUTVA)**:
   - Could one patient's treatment affect another's outcome?

For each assumption, provide:
- Whether it likely holds (Yes / Partially / No / Cannot verify)
- Evidence from the data supporting or undermining it
- Specific recommendations to address violations
- Severity rating (Low / Medium / High risk)

Be honest about limitations. Do NOT reassure the user if assumptions are likely violated.
Respond in well-structured markdown with a summary table."""


class AssumptionCheckerAgent:
    """Agent that validates causal inference assumptions."""

    def check(self, df: pd.DataFrame, treatment_col: str, outcome_col: str,
              confounders: list, treatment_name: str, control_name: str) -> str:
        """Run assumption checks and get AI interpretation."""

        # Compute statistical checks
        smd = compute_covariate_balance(df, treatment_col, confounders)
        imbalanced = smd[abs(smd) > 0.1]

        n_treated = df[treatment_col].sum()
        n_control = len(df) - n_treated
        outcome_rate_t = df[df[treatment_col] == 1][outcome_col].mean()
        outcome_rate_c = df[df[treatment_col] == 0][outcome_col].mean()

        # Check for extreme propensity score overlap issues
        from sklearn.linear_model import LogisticRegression
        try:
            lr = LogisticRegression(max_iter=1000, random_state=42)
            X = df[confounders].values
            lr.fit(X, df[treatment_col].values)
            ps = lr.predict_proba(X)[:, 1]
            ps_stats = {
                "min": round(float(ps.min()), 4),
                "max": round(float(ps.max()), 4),
                "mean": round(float(ps.mean()), 4),
                "pct_below_01": round(float((ps < 0.1).mean() * 100), 1),
                "pct_above_09": round(float((ps > 0.9).mean() * 100), 1),
            }
        except Exception:
            ps_stats = {"error": "Could not compute propensity scores"}

        prompt = f"""Evaluate the causal inference assumptions for this study:

**Study Setup**:
- Treatment: {treatment_name} (n={n_treated}) vs {control_name} (n={n_control})
- Total patients: {len(df)}
- Confounders: {len(confounders)} variables
- Outcome rate in treated: {outcome_rate_t:.3f}
- Outcome rate in control: {outcome_rate_c:.3f}

**Covariate Balance (Standardized Mean Differences)**:
- Number of imbalanced covariates (|SMD| > 0.1): {len(imbalanced)} out of {len(confounders)}
- Most imbalanced: {json.dumps({k: round(v, 3) for k, v in imbalanced.head(5).items()})}

**Propensity Score Distribution**:
{json.dumps(ps_stats, indent=2)}

**Confounders used**: {', '.join(confounders)}

Please evaluate all 4 causal assumptions and provide:
1. Assessment of each assumption with severity rating
2. A summary table
3. Overall recommendation: proceed with caution / proceed / do not proceed
4. Specific suggestions to strengthen the analysis"""

        return call_llm(SYSTEM_PROMPT, prompt)
