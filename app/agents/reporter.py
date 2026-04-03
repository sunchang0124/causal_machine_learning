"""Reporter Agent: Generates a comprehensive final report."""

from app.utils.llm import call_llm

SYSTEM_PROMPT = """You are a medical research report writer specializing in causal inference studies.

You generate comprehensive, publication-quality reports that include:
1. Executive summary (2-3 sentences for busy clinicians)
2. Background and rationale
3. Methods (causal framework, estimators used, assumptions)
4. Results (with interpretation)
5. Discussion (strengths, limitations, comparison to literature)
6. Conclusions and recommendations

Your reports should be:
- Accessible to both clinicians and data scientists
- Honest about limitations
- Clear about what IS and IS NOT a causal claim
- Actionable — what should the reader do with this information?

Use markdown formatting with clear headers, tables, and bullet points.
Include a "Key Takeaways" box at the top.

IMPORTANT: Never overstate findings. If the evidence is weak or inconclusive, say so clearly."""


class ReporterAgent:
    """Agent that generates the final analysis report."""

    def generate_report(self, study_config: dict, data_profile: dict,
                        dag_analysis: str, assumption_check: str,
                        estimation_results: dict, literature_review: str) -> str:
        """Generate a comprehensive report from all agent outputs."""

        prompt = f"""Generate a comprehensive causal inference report:

## Study Configuration
- Treatment: {study_config.get('treatment_name', 'N/A')} vs {study_config.get('control_name', 'N/A')}
- Outcome: {study_config.get('outcome_name', 'N/A')}
- Sample size: {study_config.get('n_total', 'N/A')} ({study_config.get('n_treated', 'N/A')} treated, {study_config.get('n_control', 'N/A')} control)

## Data Profile Summary
- Total variables: {data_profile['shape']['columns']}
- Confounders used: {study_config.get('n_confounders', 'N/A')}
- Missing data: handled with KNN imputation

## DAG Analysis
{dag_analysis[:1000]}

## Assumption Check
{assumption_check[:1000]}

## Estimation Results
ATE estimates: {str(estimation_results.get('ate', 'N/A'))}
HTE summary: {str({k: v for k, v in estimation_results.get('hte', {}).items() if k != 'cate'})[:500]}
Refutations: {str(estimation_results.get('refutations', 'N/A'))[:500]}
Interpretation: {estimation_results.get('interpretation', 'N/A')[:1000]}

## Literature Review
{literature_review[:1000]}

Generate the full report now. Include a Key Takeaways section at the top."""

        return call_llm(SYSTEM_PROMPT, prompt, temperature=0.2)
