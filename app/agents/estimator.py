"""Estimator Agent: Runs causal estimation and interprets results."""

import pandas as pd
import json
from app.utils.llm import call_llm
from app.utils.causal_engine import run_ate_estimation, run_hte_estimation

SYSTEM_PROMPT = """You are a causal inference results interpreter for healthcare studies.

Given the output of causal estimation methods, you provide:
1. Clear interpretation of the Average Treatment Effect (ATE)
2. Whether results are consistent across estimators
3. What the refutation tests tell us about robustness
4. Interpretation of heterogeneous treatment effects (CATE)
5. Which patient subgroups are most affected
6. Clinical significance (not just statistical significance)

IMPORTANT:
- Translate statistical results into clinical language
- Be honest about limitations and uncertainty
- Note when sample size is too small for reliable conclusions
- Distinguish between statistical significance and clinical significance
- A positive ATE means the treatment INCREASES the outcome vs control
- Explain what confidence intervals mean in practical terms

Adapt for audience:
- For clinicians: focus on "what does this mean for my patients?"
- For data scientists: include technical details about estimator properties

Respond in well-structured markdown."""


class EstimatorAgent:
    """Agent that runs causal estimation and interprets results."""

    def run_and_interpret(self, df: pd.DataFrame, treatment_col: str,
                          outcome_col: str, confounders: list,
                          treatment_name: str, control_name: str,
                          outcome_name: str, dag_structure: dict = None) -> tuple:
        """Run estimation and provide AI interpretation."""

        # Run ATE estimation (pass DAG for proper causal identification)
        ate_results, refutations = run_ate_estimation(
            df, treatment_col, outcome_col, confounders,
            dag_structure=dag_structure,
        )

        # Run HTE estimation
        cf_model = None
        try:
            hte_results, cf_model = run_hte_estimation(
                df, treatment_col, outcome_col, confounders
            )
        except Exception as e:
            hte_results = {"error": str(e)[:200]}

        # Get AI interpretation
        prompt = f"""Interpret these causal inference results:

**Study**: Effect of {treatment_name} vs {control_name} on {outcome_name}
**Sample size**: {len(df)} patients ({df[treatment_col].sum()} treated, {len(df) - df[treatment_col].sum()} control)

**ATE Estimates** (positive = {treatment_name} increases {outcome_name}):
{json.dumps(ate_results, indent=2)}

**Refutation Tests**:
{json.dumps(refutations, indent=2)}

**Heterogeneous Treatment Effects (Causal Forest)**:
{json.dumps({k: v for k, v in hte_results.items() if k != 'cate'}, indent=2)}

Please provide:
1. **Main finding**: What is the estimated causal effect? Is it significant?
2. **Consistency**: Do the estimators agree? What does disagreement mean?
3. **Robustness**: What do refutation tests tell us?
4. **Heterogeneity**: Are some patients more affected than others?
5. **Clinical interpretation**: What does this mean for treatment decisions?
6. **Limitations**: What should we be cautious about?
7. **Recommendations**: What should be done next?"""

        interpretation = call_llm(SYSTEM_PROMPT, prompt)

        return ate_results, hte_results, refutations, interpretation, cf_model
