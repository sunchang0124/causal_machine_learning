# CausalTwin: AI-Guided Causal ML for Healthcare

A multi-agent Streamlit application that guides clinicians and researchers through causal inference workflows for clinical studies — from data upload to automated reporting.

## Overview

CausalTwin combines large language model (LLM) agents with established causal inference libraries (DoWhy, EconML) to make causal machine learning accessible without deep expertise. Users are walked through a structured pipeline where AI agents assist at every step.

## Workflow

1. **Upload Data** — load your clinical dataset (CSV)
2. **Data Profiling** — automated statistical summary and quality checks
3. **Research Question** — define treatment, outcome, and study objective
4. **DAG Design** — AI-assisted or manual causal graph construction (PC / GES algorithms)
5. **Assumption Check** — validate causal assumptions with LLM guidance
6. **Estimation** — causal effect estimation using Causal Forest (EconML) with SHAP-based CATE analysis
7. **Report** — automated natural language report generation

## Installation

```bash
git clone https://github.com/sunchang0124/causal_machine_learning.git
cd causal_machine_learning
pip install -r requirements.txt
```

Set your OpenAI API key:

```bash
# Option 1: environment variable
export OPENAI_API_KEY=your_key_here

# Option 2: create a .env file
echo "OPENAI_API_KEY=your_key_here" > .env
```

## Usage

### Streamlit App

```bash
streamlit run app/main.py
```

Enter your OpenAI API key in the sidebar if not set via environment variable.

### Notebook

Open `causal_cml_cvd.ipynb` for a step-by-step analysis example on CVD/ICU data.

## Project Structure

```
.
├── app/
│   ├── main.py               # Streamlit entry point
│   ├── config.py             # App configuration
│   ├── agents/               # LLM-powered agents
│   │   ├── data_profiler.py
│   │   ├── domain_expert.py
│   │   ├── dag_designer.py
│   │   ├── assumption_checker.py
│   │   ├── estimator.py
│   │   ├── literature_reviewer.py
│   │   └── reporter.py
│   └── utils/
│       ├── causal_engine.py  # Causal inference core (DoWhy, EconML)
│       └── llm.py            # OpenAI API wrapper
├── causal_cml_cvd.ipynb      # Analysis notebook
├── causal_cml_cvd.py         # Script version
├── saved_models/             # Model artifacts
└── requirements.txt
```

## Dependencies

- [DoWhy](https://github.com/py-why/dowhy) — causal modeling and refutation
- [EconML](https://github.com/microsoft/EconML) — heterogeneous treatment effect estimation
- [causal-learn](https://github.com/py-why/causal-learn) — structure learning (PC, GES)
- [SHAP](https://github.com/shap/shap) — CATE interpretation
- [Streamlit](https://streamlit.io) — interactive UI
- OpenAI GPT-4o-mini — LLM agents

## Notes

- Data files are excluded from this repository. Bring your own dataset.
- The app is designed for research purposes and should not be used for clinical decision-making without proper validation.

## Author

Chang Sun — Maastricht University
