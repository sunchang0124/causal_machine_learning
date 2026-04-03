"""Data Profiler Agent: Understands the dataset and identifies variable roles."""

import pandas as pd
import json
from app.utils.llm import call_llm

SYSTEM_PROMPT = """You are a clinical data profiling specialist. Be CONCISE.
Analyze the dataset and provide a SHORT summary (max 300 words) with:

1. **Overview**: 1-2 sentences on what this dataset is
2. **Variable Roles** (as a table): classify each column as Treatment / Outcome / Confounder / ID / Other
3. **Data Quality**: list only columns with >10% missing values
4. **Key Concern**: one most important issue for causal analysis

Use markdown tables. Do NOT describe every column individually. Be brief."""


def profile_dataset(df: pd.DataFrame) -> dict:
    """Generate a statistical profile of the dataset."""
    profile = {
        "shape": {"rows": df.shape[0], "columns": df.shape[1]},
        "columns": {},
        "missing_summary": {},
    }

    for col in df.columns:
        col_info = {
            "dtype": str(df[col].dtype),
            "missing": int(df[col].isnull().sum()),
            "missing_pct": float(round(df[col].isnull().sum() / len(df) * 100, 1)),
            "unique": int(df[col].nunique()),
        }
        if df[col].dtype in ["int64", "float64"]:
            col_info["mean"] = float(round(df[col].mean(), 2)) if not df[col].isnull().all() else None
            col_info["std"] = float(round(df[col].std(), 2)) if not df[col].isnull().all() else None
            col_info["min"] = float(round(df[col].min(), 2)) if not df[col].isnull().all() else None
            col_info["max"] = float(round(df[col].max(), 2)) if not df[col].isnull().all() else None
        profile["columns"][col] = col_info

    profile["missing_summary"] = {
        col: info["missing_pct"]
        for col, info in profile["columns"].items()
        if info["missing_pct"] > 0
    }

    return profile


def analyze(df: pd.DataFrame) -> str:
    """Run the data profiler agent on a dataset."""
    profile = profile_dataset(df)

    user_prompt = f"""Analyze this clinical dataset for causal inference:

**Dataset**: {profile['shape']['rows']} rows, {profile['shape']['columns']} columns

**Columns and statistics**:
{json.dumps(profile['columns'], indent=2)}

**Columns with missing values**:
{json.dumps(profile['missing_summary'], indent=2)}

Please provide:
1. A summary of the dataset (what kind of study this appears to be)
2. Identify likely: treatment variables, outcome variables, confounders, and ID columns
3. Data quality assessment (missing values, potential issues)
4. Recommendations for the causal analysis setup"""

    return call_llm(SYSTEM_PROMPT, user_prompt), profile


class DataProfilerAgent:
    """Agent that profiles clinical datasets for causal analysis."""

    def __init__(self):
        self.profile = None
        self.analysis = None

    def run(self, df: pd.DataFrame) -> tuple:
        self.analysis, self.profile = analyze(df)
        return self.analysis, self.profile
