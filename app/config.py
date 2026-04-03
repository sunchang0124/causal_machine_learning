"""Configuration for the Causal ML Agent System."""

import os

# OpenAI
OPENAI_MODEL = "gpt-4o-mini"

# Load API key: .env file first, then environment variable, then empty (enter in sidebar)
_ENV_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")

def _load_api_key():
    """Load API key from .env file or environment."""
    if os.path.exists(_ENV_FILE):
        with open(_ENV_FILE) as f:
            for line in f:
                line = line.strip()
                if line.startswith("OPENAI_API_KEY=") and not line.startswith("#"):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ.get("OPENAI_API_KEY", "")

OPENAI_API_KEY = _load_api_key()

# App settings
APP_TITLE = "CausalTwin: AI-Guided Causal ML for Healthcare"
MAX_TOKENS = 2000

# Workflow steps
STEPS = [
    "Upload Data",
    "Data Profiling",
    "Research Question",
    "DAG Design",
    "Assumption Check",
    "Estimation",
    "Report",
]
