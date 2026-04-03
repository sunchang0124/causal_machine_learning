"""DAG Designer Agent: Helps construct causal directed acyclic graphs."""

import json
from app.utils.llm import call_llm

SYSTEM_PROMPT = """You are a causal inference expert specializing in DAG (Directed Acyclic Graph) design
for healthcare studies.

Your job is to help users construct a valid causal DAG by:
1. Identifying all relevant variables and their causal relationships
2. Classifying variables as: treatment, outcome, confounder, mediator, collider, or instrument
3. Drawing the DAG structure (which variables cause which)
4. Warning about potential biases (collider bias, M-bias, etc.)

IMPORTANT RULES for valid DAGs:
- Confounders: cause BOTH treatment and outcome (must adjust for these)
- Mediators: on the causal pathway from treatment to outcome (do NOT adjust)
- Colliders: caused BY both treatment and outcome (do NOT adjust — opens bias path)
- Instruments: cause treatment but NOT outcome directly (useful for IV estimation)

When designing healthcare DAGs, consider:
- Age, BMI, comorbidities are almost always confounders
- Lab values measured BEFORE treatment are confounders
- Lab values measured AFTER treatment may be mediators
- Disease severity affects both treatment choice and outcomes

Respond in well-structured markdown."""

STRUCTURED_DAG_PROMPT = """You are a causal DAG expert. Return ONLY valid JSON (no markdown, no extra text).

Given a causal study, return a JSON object with:
- "edges": list of {"from": "var_name", "to": "var_name"} representing causal edges
- "node_types": dict mapping variable name to one of "treatment", "outcome", "confounder", "mediator", "collider"
- "warnings": list of strings with potential issues

Group related confounders into categories for readability. Use short names (e.g., "Age" not "anchor_age").
Include 8-15 most important nodes. Always include the treatment and outcome nodes.
Return raw JSON only."""


class DAGDesignerAgent:
    """Agent that helps design causal DAGs for healthcare studies."""

    def design_dag(self, treatment: str, outcome: str, confounders: list,
                   data_profile: dict = None) -> str:
        """Design a DAG and return markdown analysis."""
        columns_info = ""
        if data_profile:
            columns_info = f"\nAvailable variables: {', '.join(data_profile['columns'].keys())}"

        prompt = f"""Design a causal DAG for this healthcare study:

**Treatment**: {treatment}
**Outcome**: {outcome}
**Proposed confounders**: {', '.join(confounders[:15])}{'...' if len(confounders) > 15 else ''}
{columns_info}

Please:
1. Validate the proposed confounders — are any actually mediators or colliders?
2. Classify the key variables (confounder, mediator, collider, not relevant)
3. List the most important causal edges with brief clinical justification
4. Warn about potential issues (unmeasured confounders, collider bias, etc.)

Be concise. Group related lab values together (e.g., "Liver markers" instead of listing each)."""

        return call_llm(SYSTEM_PROMPT, prompt)

    def design_dag_structured(self, treatment: str, outcome: str, confounders: list) -> dict:
        """Design a DAG and return structured edges for visualization."""
        prompt = f"""Design a causal DAG for:
Treatment: {treatment}
Outcome: {outcome}
Confounders: {', '.join(confounders[:15])}

Return JSON with edges, node_types, and warnings.
Group related variables (e.g., "Liver Markers" for AST/ALT/Bilirubin).
Use short readable names."""

        response = call_llm(STRUCTURED_DAG_PROMPT, prompt, temperature=0.2)

        text = response.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            text = text.rsplit("```", 1)[0]
        text = text.strip()

        try:
            dag = json.loads(text)
            if "edges" in dag and "node_types" in dag:
                return dag
        except (json.JSONDecodeError, TypeError):
            pass

        # Fallback: build a simple DAG from the study config
        return self._fallback_dag(treatment, outcome, confounders)

    def _fallback_dag(self, treatment, outcome, confounders):
        """Build a basic DAG if LLM response can't be parsed."""
        edges = []
        node_types = {treatment: "treatment", outcome: "outcome"}

        # Add confounders (limit to 15 for readability)
        for c in confounders[:15]:
            node_types[c] = "confounder"
            edges.append({"from": c, "to": treatment})
            edges.append({"from": c, "to": outcome})

        edges.append({"from": treatment, "to": outcome})

        return {
            "edges": edges,
            "node_types": node_types,
            "warnings": ["This is a fallback DAG — all confounders assumed to cause both treatment and outcome."],
        }

    def validate_dag(self, dag_edges: list, treatment: str, outcome: str) -> str:
        """Validate a user-proposed DAG for common issues."""
        prompt = f"""Validate this proposed causal DAG:

Treatment: {treatment}
Outcome: {outcome}
Edges: {json.dumps(dag_edges)}

Check for:
1. Is the DAG acyclic? (no loops)
2. Are there any collider bias risks?
3. Are confounders correctly identified?
4. Are there likely unmeasured confounders?
5. Is the backdoor criterion satisfied for identifying the causal effect?
6. Any other concerns?"""

        return call_llm(SYSTEM_PROMPT, prompt)
