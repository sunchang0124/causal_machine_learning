"""Domain Expert Agent: Healthcare specialist that helps define the causal question."""

import json
from app.utils.llm import call_llm, call_llm_with_history

SYSTEM_PROMPT = """You are a clinical research specialist in oncology and cardiovascular medicine.
You help researchers design causal studies by:

1. Understanding the clinical context of their data
2. Helping formulate precise causal questions
3. Identifying which variables are treatments, outcomes, and confounders
4. Explaining the clinical rationale for causal relationships

Your expertise includes:
- CML (Chronic Myeloid Leukemia) treatments: TKIs (imatinib, dasatinib, nilotinib, ponatinib, bosutinib)
- Cardiovascular disease risk factors and biomarkers
- Drug side effects and cardiotoxicity
- Clinical lab values and their interpretation

When the user describes their data and goals, help them formulate:
1. A clear causal question (e.g., "Does Drug A cause more CVD than Drug B?")
2. Treatment definition (binary, multi-arm, continuous dose)
3. Outcome definition (what exactly counts as the outcome)
4. A list of confounders with clinical justification for each

Adapt your communication style:
- For clinicians: use medical terminology freely, focus on clinical reasoning
- For data scientists: explain the medical rationale behind variable selections

Always respond in well-structured markdown."""

STRUCTURED_PROMPT = """You are a clinical research specialist. Given a dataset, suggest research questions
and return ONLY valid JSON (no markdown, no explanation before/after the JSON).

Return a JSON array of 3-5 research questions. Each element must have exactly these keys:
- "title": short name for the question (e.g., "Dasatinib vs Imatinib CVD Risk")
- "question": the causal question in plain language
- "treatment_col": column name for treatment group
- "control_col": column name for control group
- "treatment_name": human-readable treatment name
- "control_name": human-readable control name
- "outcome_col": column name for outcome
- "outcome_definition": one of "label >= 1", "label == 2", or "Both"
- "outcome_name": human-readable outcome name
- "confounders": list of column names to adjust for
- "rationale": 1-2 sentence clinical rationale

IMPORTANT: Only use column names that exist in the dataset. Return raw JSON only."""


class DomainExpertAgent:
    """Agent that provides healthcare domain expertise for causal study design."""

    def __init__(self):
        self.conversation = []

    def ask(self, user_message: str, data_profile: dict = None) -> str:
        """Ask the domain expert a question."""
        context = ""
        if data_profile and not self.conversation:
            context = f"\n\nDataset context: {data_profile['shape']['rows']} patients, "
            context += f"columns include: {', '.join(list(data_profile['columns'].keys())[:20])}..."

        self.conversation.append({
            "role": "user",
            "content": user_message + context,
        })

        response = call_llm_with_history(SYSTEM_PROMPT, self.conversation)

        self.conversation.append({
            "role": "assistant",
            "content": response,
        })

        return response

    def suggest_research_question(self, data_profile: dict) -> str:
        """Suggest causal research questions (human-readable markdown)."""
        columns = list(data_profile["columns"].keys())
        prompt = f"""Based on this clinical dataset with the following variables:
{', '.join(columns)}

Dataset has {data_profile['shape']['rows']} patients.

Please suggest 3-5 meaningful causal research questions that could be investigated with this data.
For each question, specify:
1. The causal question in plain language
2. Treatment variable(s)
3. Outcome variable(s)
4. Key confounders to adjust for
5. Clinical importance / why this matters

Focus on questions that are:
- Clinically meaningful
- Feasible with this sample size
- Relevant to treatment decision-making"""

        return self.ask(prompt, data_profile)

    def suggest_structured_questions(self, data_profile: dict) -> list:
        """Suggest research questions as structured JSON for auto-filling the form."""
        columns = list(data_profile["columns"].keys())
        prompt = f"""Dataset columns: {', '.join(columns)}
Dataset has {data_profile['shape']['rows']} patients.

Suggest 3-5 causal research questions using ONLY these exact column names.
Return ONLY a JSON array, no other text."""

        response = call_llm(STRUCTURED_PROMPT, prompt, temperature=0.2)

        # Parse JSON from response (handle possible markdown wrapping)
        text = response.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            text = text.rsplit("```", 1)[0]
        text = text.strip()

        try:
            questions = json.loads(text)
            # Validate each question has required keys
            required = {"title", "question", "treatment_col", "control_col",
                        "treatment_name", "control_name", "outcome_col",
                        "outcome_definition", "outcome_name", "confounders", "rationale"}
            valid = [q for q in questions if required.issubset(q.keys())]
            return valid if valid else []
        except (json.JSONDecodeError, TypeError):
            return []
