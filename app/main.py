"""
CausalTwin: AI-Guided Causal ML for Healthcare
Multi-agent Streamlit application for causal inference in clinical studies.
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import APP_TITLE, STEPS
from app.agents.data_profiler import DataProfilerAgent
from app.agents.domain_expert import DomainExpertAgent
from app.agents.dag_designer import DAGDesignerAgent
from app.agents.assumption_checker import AssumptionCheckerAgent
from app.agents.estimator import EstimatorAgent
from app.agents.literature_reviewer import LiteratureReviewerAgent
from app.agents.reporter import ReporterAgent
from app.utils.causal_engine import (
    impute_missing, compute_covariate_balance,
    plot_covariate_balance, plot_results,
    save_model_artifacts,
    run_pc_algorithm, run_ges_algorithm,
    encode_categorical_columns,
)

# ─── Page Config ─────────────────────────────────────────────────────────────

st.set_page_config(page_title=APP_TITLE, layout="wide", page_icon="⚕️")

# ─── Session State Initialization ────────────────────────────────────────────

defaults = {
    "step": 0,
    "df": None,
    "data_profile": None,
    "data_analysis": None,
    "study_config": {},
    "dag_analysis": None,
    "dag_structure": None,
    "dag_method": None,
    "manual_edges": [],
    "manual_node_types": {},
    "assumption_check": None,
    "df_analysis": None,
    "confounders_final": None,
    "ate_results": None,
    "hte_results": None,
    "refutations": None,
    "estimation_interpretation": None,
    "literature_review": None,
    "report": None,
    "domain_expert": DomainExpertAgent(),
    "suggested_questions": None,
    "selected_question_idx": None,
}

for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


# ─── Helper: render DAG with matplotlib ──────────────────────────────────────

def render_dag(dag_structure):
    """Render a clean, layered DAG using matplotlib + networkx."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import networkx as nx

    node_types = dag_structure.get("node_types", {})
    edges = dag_structure.get("edges", [])

    G = nx.DiGraph()
    for node in node_types:
        G.add_node(node)
    for edge in edges:
        src, dst = edge.get("from", ""), edge.get("to", "")
        if src and dst and src in node_types and dst in node_types:
            G.add_edge(src, dst)

    # Color scheme
    color_map = {
        "treatment": "#E74C3C",
        "outcome": "#2ECC71",
        "confounder": "#5DADE2",
        "mediator": "#F4D03F",
        "collider": "#E67E22",
    }

    # Build layered layout: treatment left, outcome right, confounders in between
    treatment_nodes = [n for n, t in node_types.items() if t == "treatment"]
    outcome_nodes = [n for n, t in node_types.items() if t == "outcome"]
    confounder_nodes = [n for n, t in node_types.items() if t == "confounder"]
    other_nodes = [n for n, t in node_types.items() if t not in ("treatment", "outcome", "confounder")]

    pos = {}
    # Treatment on the left
    for i, n in enumerate(treatment_nodes):
        pos[n] = (0, -i)
    # Outcome on the right
    for i, n in enumerate(outcome_nodes):
        pos[n] = (4, -i)
    # Confounders spread in the middle, stacked vertically
    n_conf = len(confounder_nodes)
    for i, n in enumerate(confounder_nodes):
        y = (n_conf - 1) / 2 - i  # center them vertically
        pos[n] = (2, y)
    # Others below
    for i, n in enumerate(other_nodes):
        pos[n] = (2, -(n_conf / 2 + 1 + i))

    node_colors = [color_map.get(node_types.get(n, ""), "#BDC3C7") for n in G.nodes()]

    fig_height = max(6, n_conf * 0.6 + 2)
    fig, ax = plt.subplots(figsize=(12, fig_height))

    nx.draw_networkx_edges(
        G, pos, ax=ax, edge_color="#7F8C8D", arrows=True,
        arrowsize=20, arrowstyle="-|>", connectionstyle="arc3,rad=0.1",
        width=1.5, min_source_margin=25, min_target_margin=25,
    )

    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_color=node_colors,
        node_size=2500, edgecolors="#2C3E50", linewidths=1.5,
    )

    nx.draw_networkx_labels(
        G, pos, ax=ax, font_size=9, font_weight="bold", font_family="sans-serif",
    )

    # Legend
    legend_items = [
        mpatches.Patch(color="#E74C3C", label="Treatment"),
        mpatches.Patch(color="#2ECC71", label="Outcome"),
        mpatches.Patch(color="#5DADE2", label="Confounder"),
    ]
    if any(t == "mediator" for t in node_types.values()):
        legend_items.append(mpatches.Patch(color="#F4D03F", label="Mediator"))
    if any(t == "collider" for t in node_types.values()):
        legend_items.append(mpatches.Patch(color="#E67E22", label="Collider"))

    ax.legend(handles=legend_items, loc="upper left", fontsize=10, framealpha=0.9)
    ax.set_title("Causal Directed Acyclic Graph (DAG)", fontsize=14, fontweight="bold", pad=15)
    ax.axis("off")
    plt.tight_layout()

    return fig


def _generate_dag_html(dag_structure):
    """Generate a standalone interactive HTML DAG using vis.js (no install needed)."""
    node_types = dag_structure.get("node_types", {})
    edges = dag_structure.get("edges", [])

    color_map = {
        "treatment": "#E74C3C",
        "outcome": "#2ECC71",
        "confounder": "#5DADE2",
        "mediator": "#F4D03F",
        "collider": "#E67E22",
    }

    # Build vis.js nodes
    vis_nodes = []
    for i, (node, ntype) in enumerate(node_types.items()):
        color = color_map.get(ntype, "#BDC3C7")
        font_color = "white" if ntype in ("treatment", "outcome", "collider") else "#2C3E50"
        # Assign levels for hierarchical layout
        if ntype == "treatment":
            level = 0
        elif ntype == "outcome":
            level = 2
        else:
            level = 1
        vis_nodes.append(
            f'{{id: {i}, label: "{node}", color: {{background: "{color}", border: "#2C3E50"}},'
            f' font: {{color: "{font_color}", size: 14, face: "Arial"}},'
            f' shape: "box", level: {level},'
            f' title: "{ntype.capitalize()}"}}'
        )

    node_id_map = {node: i for i, node in enumerate(node_types.keys())}

    vis_edges = []
    for edge in edges:
        src = edge.get("from", "")
        dst = edge.get("to", "")
        if src in node_id_map and dst in node_id_map:
            vis_edges.append(
                f'{{from: {node_id_map[src]}, to: {node_id_map[dst]},'
                f' arrows: "to", color: {{color: "#7F8C8D"}}}}'
            )

    # Legend HTML
    legend_items = "".join(
        f'<span style="display:inline-block;width:14px;height:14px;'
        f'background:{c};border-radius:3px;margin-right:5px;vertical-align:middle;"></span>'
        f'<span style="margin-right:15px;">{t.capitalize()}</span>'
        for t, c in color_map.items()
        if any(nt == t for nt in node_types.values())
    )

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Causal DAG - CausalTwin</title>
<script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
<style>
  body {{ font-family: Arial, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; }}
  h1 {{ color: #2C3E50; font-size: 22px; }}
  #dag {{ width: 100%; height: 600px; border: 1px solid #ddd; background: white; border-radius: 8px; }}
  .legend {{ margin: 15px 0; font-size: 14px; }}
  .info {{ color: #666; font-size: 13px; margin-top: 10px; }}
</style>
</head><body>
<h1>Causal Directed Acyclic Graph (DAG)</h1>
<div class="legend">{legend_items}</div>
<div id="dag"></div>
<p class="info">Drag nodes to rearrange. Scroll to zoom. Hover for variable type.</p>
<script>
  var nodes = new vis.DataSet([{", ".join(vis_nodes)}]);
  var edges = new vis.DataSet([{", ".join(vis_edges)}]);
  var container = document.getElementById("dag");
  var data = {{ nodes: nodes, edges: edges }};
  var options = {{
    layout: {{ hierarchical: {{ direction: "LR", sortMethod: "directed", levelSeparation: 250, nodeSpacing: 80 }} }},
    physics: false,
    edges: {{ smooth: {{ type: "cubicBezier" }} }},
    interaction: {{ hover: true, dragNodes: true, zoomView: true }},
  }};
  new vis.Network(container, data, options);
</script>
</body></html>"""

    return html


# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚕️ CausalTwin")
    st.caption("AI-Guided Causal ML for Healthcare")

    st.divider()
    st.subheader("Workflow Progress")
    for i, step_name in enumerate(STEPS):
        if i < st.session_state.step:
            # Clickable — go back to completed steps
            if st.button(f"✅ {step_name}", key=f"nav_{i}", use_container_width=True):
                st.session_state.step = i
                st.rerun()
        elif i == st.session_state.step:
            st.markdown(f"▶️ **{step_name}**")
        else:
            st.markdown(f"⬜ {step_name}")

    st.divider()
    st.subheader("Agents")
    agents_info = {
        "Data Profiler": "Analyzes dataset structure and quality",
        "Domain Expert": "Clinical knowledge for study design",
        "DAG Designer": "Constructs causal graphs",
        "Assumption Checker": "Validates causal assumptions",
        "Estimator": "Runs causal effect estimation",
        "Literature Reviewer": "Searches PubMed for prior studies",
        "Reporter": "Generates final analysis report",
    }
    for name, desc in agents_info.items():
        st.caption(f"🤖 **{name}**: {desc}")

    st.divider()
    st.caption("🧠 Powered by **GPT-4o-mini** (OpenAI)")
    api_key = st.text_input("OpenAI API Key", type="password",
                            value=os.environ.get("OPENAI_API_KEY", ""))
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
        from app import config
        config.OPENAI_API_KEY = api_key


# ─── Main Content ────────────────────────────────────────────────────────────

st.title(APP_TITLE)

# ─── Step 0: Upload Data ─────────────────────────────────────────────────────

if st.session_state.step == 0:
    st.header("Step 1: Upload Your Clinical Data")
    st.info("Upload a CSV file with patient-level data. The system will analyze it and guide you through causal analysis.")

    col1, col2 = st.columns(2)

    with col1:
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.session_state.df = df
            st.success(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
            st.dataframe(df.head(10), use_container_width=True)

    with col2:
        use_sample = st.button("Use the Sample Dataset")
        if use_sample:
            sample_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "ICU_mortality.csv"
            )
            if os.path.exists(sample_path):
                df = pd.read_csv(sample_path)
                st.session_state.df = df
                st.success(f"Loaded sample: {df.shape[0]} rows, {df.shape[1]} columns")
                st.dataframe(df.head(10), use_container_width=True)

    if st.session_state.df is not None:
        if st.button("Proceed to Data Profiling →", type="primary"):
            st.session_state.step = 1
            st.rerun()


# ─── Step 1: Data Profiling ──────────────────────────────────────────────────

elif st.session_state.step == 1:
    st.header("Step 2: Data Profiling")

    # Cached: only call API once
    if st.session_state.data_analysis is None:
        st.info("🤖 **Data Profiler Agent** is analyzing your dataset...")
        with st.spinner("Data Profiler Agent is working..."):
            agent = DataProfilerAgent()
            analysis, profile = agent.run(st.session_state.df)
            st.session_state.data_analysis = analysis
            st.session_state.data_profile = profile

    st.markdown(st.session_state.data_analysis)

    with st.expander("Full Data Profile (statistics per column)"):
        profile = st.session_state.data_profile
        profile_df = pd.DataFrame(profile["columns"]).T
        st.dataframe(profile_df, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back"):
            st.session_state.step = 0
            st.rerun()
    with col2:
        if st.button("Proceed to Research Question →", type="primary"):
            st.session_state.step = 2
            st.rerun()


# ─── Step 2: Research Question ───────────────────────────────────────────────

elif st.session_state.step == 2:
    st.header("Step 3: Define Your Research Question")
    st.info("🤖 **Domain Expert Agent** helps you formulate the causal question. "
            "Get AI suggestions, pick one, then review/adjust the auto-filled configuration.")

    all_cols = list(st.session_state.df.columns)

    # ── Part 1: AI Suggestions ───────────────────────────────────────────────
    st.subheader("1. Get AI-Suggested Research Questions")

    if st.session_state.suggested_questions is None:
        if st.button("Ask Domain Expert for Suggestions", type="primary"):
            with st.spinner("Domain Expert is analyzing your data and generating research questions..."):
                questions = st.session_state.domain_expert.suggest_structured_questions(
                    st.session_state.data_profile
                )
                st.session_state.suggested_questions = questions
                st.session_state.selected_question_idx = None
                st.rerun()
    else:
        st.caption("Suggestions loaded from previous run.")

    if st.session_state.suggested_questions:
        questions = st.session_state.suggested_questions

        if not questions:
            st.warning("Could not parse structured suggestions. Use manual configuration below.")
        else:
            st.success(f"Generated {len(questions)} research questions. Pick one:")

            for i, q in enumerate(questions):
                with st.expander(f"**Option {i+1}: {q['title']}**", expanded=(i == 0)):
                    st.markdown(f"**Question**: {q['question']}")
                    st.markdown(f"**Treatment**: {q['treatment_name']} (`{q['treatment_col']}`) "
                                f"vs {q['control_name']} (`{q['control_col']}`)")
                    st.markdown(f"**Outcome**: {q['outcome_name']} (`{q['outcome_col']}`, "
                                f"definition: `{q['outcome_definition']}`)")
                    st.markdown(f"**Confounders** ({len(q['confounders'])}): "
                                f"{', '.join(q['confounders'][:10])}"
                                f"{'...' if len(q['confounders']) > 10 else ''}")
                    st.markdown(f"**Rationale**: {q['rationale']}")

                    if st.button(f"Select This Question", key=f"select_q_{i}"):
                        st.session_state.selected_question_idx = i
                        st.rerun()

    # ── Part 2: Chat with Domain Expert ──────────────────────────────────────
    st.divider()
    st.subheader("2. Chat with Domain Expert (optional)")
    st.caption("Ask questions to refine your understanding before finalizing the study design.")

    user_q = st.text_area("Ask the domain expert anything about your study design:")
    if user_q and st.button("Ask"):
        with st.spinner("Domain Expert is responding..."):
            response = st.session_state.domain_expert.ask(
                user_q, st.session_state.data_profile
            )
            st.markdown(response)

    # ── Part 3: Study Configuration (auto-filled or manual) ──────────────────
    st.divider()
    st.subheader("3. Review & Adjust Study Configuration")

    selected = None
    if (st.session_state.selected_question_idx is not None
            and st.session_state.suggested_questions):
        selected = st.session_state.suggested_questions[st.session_state.selected_question_idx]
        st.info(f"Auto-filled from: **{selected['title']}** — adjust as needed below.")

    def _col_index(col_name, default=0):
        return all_cols.index(col_name) if col_name in all_cols else default

    # ── Treatment definition ─────────────────────────────────────────────
    st.markdown("##### Treatment & Control")

    treatment_mode = st.radio(
        "How is treatment defined in your data?",
        ["Single binary column (0/1)", "Two separate columns (e.g. drug dose columns)"],
        index=1 if selected and selected.get("control_col") else 0,
        help="Choose 'single binary' if you have one column where 1=treated, 0=control. "
             "Choose 'two columns' if treatment and control are in separate columns (e.g. drug doses).",
    )

    if treatment_mode == "Single binary column (0/1)":
        treatment_col = st.selectbox(
            "Treatment column (1=treated, 0=control)", all_cols,
            index=_col_index(selected["treatment_col"]) if selected else 0)
        control_col = treatment_col  # same column
        treatment_name = st.text_input(
            "Treatment group name",
            value=selected["treatment_name"] if selected else "Treatment")
        control_name = st.text_input(
            "Control group name",
            value=selected["control_name"] if selected else "Control")
    else:
        col_t, col_c = st.columns(2)
        with col_t:
            treatment_col = st.selectbox(
                "Treatment column", all_cols,
                index=_col_index(selected["treatment_col"]) if selected else 0)
            treatment_name = st.text_input(
                "Treatment name",
                value=selected["treatment_name"] if selected else "Treatment")
        with col_c:
            control_col = st.selectbox(
                "Control column", all_cols,
                index=_col_index(selected["control_col"]) if selected else
                      min(1, len(all_cols) - 1))
            control_name = st.text_input(
                "Control name",
                value=selected["control_name"] if selected else "Control")

    # ── Outcome definition ───────────────────────────────────────────────
    st.markdown("##### Outcome")

    outcome_col = st.selectbox(
        "Outcome column", all_cols,
        index=_col_index(selected["outcome_col"]) if selected else 0)

    # Detect outcome type from the data
    outcome_series = st.session_state.df[outcome_col]
    unique_vals = sorted(outcome_series.dropna().unique())
    n_unique = len(unique_vals)

    if n_unique == 2 and set(unique_vals).issubset({0, 1, 0.0, 1.0}):
        # Already binary
        st.caption(f"Detected: binary column (values: {unique_vals})")
        outcome_definition = "binary_as_is"
        outcome_def_label = "Binary (use as-is)"
    elif n_unique <= 10:
        # Categorical / ordinal — let user pick threshold
        st.caption(f"Detected: categorical column (unique values: {unique_vals})")
        outcome_threshold_mode = st.radio(
            "How should the outcome be binarized?",
            ["Use as-is (already binary)", f"Positive if >= threshold", f"Positive if == specific value"],
            index=1,
        )
        if "as-is" in outcome_threshold_mode:
            outcome_definition = "binary_as_is"
        elif ">=" in outcome_threshold_mode:
            threshold = st.number_input("Threshold (outcome >= this = positive)",
                                        value=float(min(1, max(unique_vals))),
                                        step=1.0)
            outcome_definition = f"gte_{threshold}"
        else:
            eq_val = st.selectbox("Positive if outcome equals", unique_vals)
            outcome_definition = f"eq_{eq_val}"
    else:
        # Continuous
        st.caption(f"Detected: continuous column (range: {outcome_series.min():.2f} – {outcome_series.max():.2f})")
        outcome_def_mode = st.radio(
            "How should the outcome be used?",
            ["Use as continuous (no binarization)", "Binarize with threshold"],
            index=0,
        )
        if "continuous" in outcome_def_mode:
            outcome_definition = "continuous"
        else:
            threshold = st.number_input("Threshold (outcome >= this = positive)",
                                        value=float(outcome_series.median()),
                                        step=0.1)
            outcome_definition = f"gte_{threshold}"

    outcome_name = st.text_input(
        "Outcome name (human-readable)",
        value=selected["outcome_name"] if selected else outcome_col)

    # ── Confounders ──────────────────────────────────────────────────────
    st.markdown("##### Confounders")

    if selected:
        default_confounders = [c for c in selected["confounders"] if c in all_cols]
    else:
        exclude_cols = {treatment_col, control_col, outcome_col}
        # Auto-exclude columns that look like IDs
        for c in all_cols:
            if c.lower() in ("id", "subject_id", "patient_id", "index"):
                exclude_cols.add(c)
            elif c.lower().endswith("_id"):
                exclude_cols.add(c)
        default_confounders = [c for c in all_cols if c not in exclude_cols]

    confounders = st.multiselect("Confounders (variables to adjust for)",
                                  all_cols, default=default_confounders)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back"):
            st.session_state.step = 1
            st.rerun()
    with col2:
        if st.button("Save Configuration & Proceed →", type="primary"):
            st.session_state.study_config = {
                "treatment_col": treatment_col,
                "control_col": control_col,
                "treatment_mode": treatment_mode,
                "treatment_name": treatment_name,
                "control_name": control_name,
                "outcome_col": outcome_col,
                "outcome_definition": outcome_definition,
                "outcome_name": outcome_name,
                "confounders": confounders,
            }
            # Clear downstream cached results when config changes
            st.session_state.dag_analysis = None
            st.session_state.dag_structure = None
            st.session_state.assumption_check = None
            st.session_state.df_analysis = None
            st.session_state.ate_results = None
            st.session_state.literature_review = None
            st.session_state.report = None
            st.session_state.step = 3
            st.rerun()


# ─── Step 3: DAG Design ─────────────────────────────────────────────────────

elif st.session_state.step == 3:
    st.header("Step 4: Causal DAG Design")

    config = st.session_state.study_config

    # ── Method selection ─────────────────────────────────────────────────
    st.subheader("Choose DAG Construction Method")

    dag_method = st.radio(
        "How would you like to build the causal graph?",
        [
            "LLM-Based (AI expert opinion)",
            "PC Algorithm (constraint-based, data-driven)",
            "GES Algorithm (score-based, data-driven)",
            "Domain Expert (manual — build it yourself)",
        ],
        index=0,
        help="LLM uses AI domain knowledge. PC and GES learn structure from your data. Manual lets you draw it.",
    )

    # ── LLM-Based ────────────────────────────────────────────────────────
    if dag_method == "LLM-Based (AI expert opinion)":
        st.info("🤖 **DAG Designer Agent** uses clinical domain knowledge (GPT-4o-mini) "
                "to propose a causal graph.")

        if st.session_state.dag_method != "llm" or st.session_state.dag_structure is None:
            if st.button("Generate DAG with AI", type="primary"):
                with st.spinner("DAG Designer Agent is constructing the causal graph..."):
                    agent = DAGDesignerAgent()
                    dag_text = agent.design_dag(
                        treatment=config["treatment_name"],
                        outcome=config["outcome_name"],
                        confounders=config["confounders"],
                        data_profile=st.session_state.data_profile,
                    )
                    dag_struct = agent.design_dag_structured(
                        treatment=config["treatment_name"],
                        outcome=config["outcome_name"],
                        confounders=config["confounders"],
                    )
                    st.session_state.dag_analysis = dag_text
                    st.session_state.dag_structure = dag_struct
                    st.session_state.dag_method = "llm"
                    st.rerun()

    # ── PC Algorithm ─────────────────────────────────────────────────────
    elif dag_method == "PC Algorithm (constraint-based, data-driven)":
        st.info(
            "**PC Algorithm** learns the causal graph from data using conditional independence tests "
            "(Fisher's z-test). Edges represent statistically detected dependencies."
        )

        alpha = st.slider("Significance level (alpha)", 0.001, 0.20, 0.05, 0.005,
                          help="Lower alpha = fewer edges (stricter). Higher = more edges.")

        if st.session_state.dag_method != "pc" or st.session_state.dag_structure is None:
            if st.button("Run PC Algorithm", type="primary"):
                with st.spinner("Running PC algorithm on your data..."):
                    df = st.session_state.df.copy()
                    # Use treatment column based on mode
                    treatment_mode = config.get("treatment_mode", "Single binary column (0/1)")
                    if "Single binary" in treatment_mode:
                        t_col = config["treatment_col"]
                    else:
                        df["_treatment"] = (df[config["treatment_col"]] > 0).astype(int)
                        t_col = "_treatment"

                    # Limit confounders to numeric columns
                    valid_conf = [c for c in config["confounders"]
                                  if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]

                    try:
                        dag_struct = run_pc_algorithm(
                            df, t_col, config["outcome_col"], valid_conf, alpha=alpha,
                        )
                        st.session_state.dag_structure = dag_struct
                        st.session_state.dag_analysis = (
                            f"DAG learned using the **PC algorithm** (alpha={alpha}) "
                            f"on {len(df)} samples with {len(valid_conf)} variables.\n\n"
                            f"The PC algorithm uses conditional independence tests to discover "
                            f"the causal skeleton, then orients edges using v-structures.\n\n"
                            f"**Edges found**: {len(dag_struct['edges'])}"
                        )
                        st.session_state.dag_method = "pc"
                        st.rerun()
                    except Exception as e:
                        st.error(f"PC algorithm failed: {e}")

    # ── GES Algorithm ────────────────────────────────────────────────────
    elif dag_method == "GES Algorithm (score-based, data-driven)":
        st.info(
            "**GES (Greedy Equivalence Search)** learns the causal graph by optimizing "
            "the BIC score. It searches over DAG equivalence classes to find the best-fitting structure."
        )

        if st.session_state.dag_method != "ges" or st.session_state.dag_structure is None:
            if st.button("Run GES Algorithm", type="primary"):
                with st.spinner("Running GES algorithm on your data..."):
                    df = st.session_state.df.copy()
                    treatment_mode = config.get("treatment_mode", "Single binary column (0/1)")
                    if "Single binary" in treatment_mode:
                        t_col = config["treatment_col"]
                    else:
                        df["_treatment"] = (df[config["treatment_col"]] > 0).astype(int)
                        t_col = "_treatment"

                    valid_conf = [c for c in config["confounders"]
                                  if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]

                    try:
                        dag_struct = run_ges_algorithm(
                            df, t_col, config["outcome_col"], valid_conf,
                        )
                        st.session_state.dag_structure = dag_struct
                        st.session_state.dag_analysis = (
                            f"DAG learned using the **GES algorithm** (BIC score) "
                            f"on {len(df)} samples with {len(valid_conf)} variables.\n\n"
                            f"GES uses a greedy forward-backward search over equivalence classes "
                            f"to find the structure that best fits the data.\n\n"
                            f"**Edges found**: {len(dag_struct['edges'])}"
                        )
                        st.session_state.dag_method = "ges"
                        st.rerun()
                    except Exception as e:
                        st.error(f"GES algorithm failed: {e}")

    # ── Manual / Domain Expert ───────────────────────────────────────────
    elif dag_method == "Domain Expert (manual — build it yourself)":
        st.info("Build the causal graph manually by adding nodes, classifying them, and drawing edges.")

        # Node management
        st.markdown("##### 1. Define Nodes")

        treatment_node = config["treatment_name"]
        outcome_node = config["outcome_name"]

        # Initialize manual state
        if not st.session_state.manual_node_types:
            st.session_state.manual_node_types = {
                treatment_node: "treatment",
                outcome_node: "outcome",
            }
            for c in config["confounders"][:10]:
                st.session_state.manual_node_types[c] = "confounder"

        st.caption(f"Treatment: **{treatment_node}** | Outcome: **{outcome_node}** (fixed)")

        # Add new nodes
        col_add1, col_add2, col_add3 = st.columns([2, 1, 1])
        with col_add1:
            available_vars = [c for c in st.session_state.df.columns
                              if c not in st.session_state.manual_node_types]
            new_node = st.selectbox("Add a variable as node", [""] + available_vars, key="add_node_select")
        with col_add2:
            new_type = st.selectbox("Type", ["confounder", "mediator", "collider"], key="add_node_type")
        with col_add3:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Add Node") and new_node:
                st.session_state.manual_node_types[new_node] = new_type
                st.rerun()

        # Show current nodes with ability to remove or change type
        st.markdown("**Current nodes:**")
        nodes_to_remove = []
        node_items = list(st.session_state.manual_node_types.items())
        n_cols = 3
        cols = st.columns(n_cols)
        for i, (node, ntype) in enumerate(node_items):
            with cols[i % n_cols]:
                is_fixed = ntype in ("treatment", "outcome")
                label = f"{'🔴' if ntype=='treatment' else '🟢' if ntype=='outcome' else '🔵' if ntype=='confounder' else '🟡' if ntype=='mediator' else '🟠'} **{node}** ({ntype})"
                if is_fixed:
                    st.markdown(label)
                else:
                    col_l, col_r = st.columns([3, 1])
                    with col_l:
                        st.markdown(label)
                    with col_r:
                        if st.button("✕", key=f"rm_{node}"):
                            nodes_to_remove.append(node)

        for node in nodes_to_remove:
            st.session_state.manual_node_types.pop(node, None)
            st.session_state.manual_edges = [
                e for e in st.session_state.manual_edges
                if e["from"] != node and e["to"] != node
            ]
            st.rerun()

        # Edge management
        st.markdown("---")
        st.markdown("##### 2. Define Edges (causal relationships)")
        st.caption("An edge from A → B means \"A causes B\" or \"A influences B\".")

        all_nodes = list(st.session_state.manual_node_types.keys())

        col_e1, col_e2, col_e3 = st.columns([2, 2, 1])
        with col_e1:
            edge_from = st.selectbox("From (cause)", all_nodes, key="edge_from")
        with col_e2:
            edge_to = st.selectbox("To (effect)", [n for n in all_nodes if n != edge_from], key="edge_to")
        with col_e3:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Add Edge →"):
                new_edge = {"from": edge_from, "to": edge_to}
                if new_edge not in st.session_state.manual_edges:
                    st.session_state.manual_edges.append(new_edge)
                    st.rerun()

        # Quick-add common patterns
        with st.expander("Quick-add: common confounder pattern"):
            st.caption("Add edges from a confounder to both treatment and outcome at once.")
            quick_conf = st.selectbox(
                "Confounder",
                [n for n in all_nodes if st.session_state.manual_node_types.get(n) == "confounder"],
                key="quick_conf",
            )
            if quick_conf and st.button("Add confounder edges"):
                e1 = {"from": quick_conf, "to": treatment_node}
                e2 = {"from": quick_conf, "to": outcome_node}
                for e in [e1, e2]:
                    if e not in st.session_state.manual_edges:
                        st.session_state.manual_edges.append(e)
                st.rerun()

        # Show and manage edges
        if st.session_state.manual_edges:
            st.markdown("**Current edges:**")
            edges_to_remove = []
            for i, edge in enumerate(st.session_state.manual_edges):
                col_l, col_r = st.columns([4, 1])
                with col_l:
                    st.markdown(f"`{edge['from']}` → `{edge['to']}`")
                with col_r:
                    if st.button("✕", key=f"rm_edge_{i}"):
                        edges_to_remove.append(i)
            for idx in sorted(edges_to_remove, reverse=True):
                st.session_state.manual_edges.pop(idx)
                st.rerun()
        else:
            st.caption("No edges added yet. Add edges above or use the quick-add tool.")

        # Build and apply
        st.markdown("---")
        if st.button("Build DAG from manual specification", type="primary"):
            # Make sure treatment → outcome edge exists
            t_to_o = {"from": treatment_node, "to": outcome_node}
            all_edges = list(st.session_state.manual_edges)
            if t_to_o not in all_edges:
                all_edges.append(t_to_o)

            dag_struct = {
                "edges": all_edges,
                "node_types": dict(st.session_state.manual_node_types),
                "warnings": [],
            }
            st.session_state.dag_structure = dag_struct
            st.session_state.dag_analysis = (
                f"DAG manually constructed by domain expert.\n\n"
                f"**Nodes**: {len(dag_struct['node_types'])} | "
                f"**Edges**: {len(dag_struct['edges'])}"
            )
            st.session_state.dag_method = "manual"
            st.rerun()

    # ── Display the DAG (shared across all methods) ──────────────────────
    st.divider()
    st.subheader("Causal DAG")

    if st.session_state.dag_structure:
        dag_struct = st.session_state.dag_structure

        try:
            fig = render_dag(dag_struct)
            st.pyplot(fig)

            import io
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
            buf.seek(0)

            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.download_button(
                    label="Download DAG as PNG",
                    data=buf, file_name="causal_dag.png", mime="image/png",
                )
            with col_dl2:
                dag_html = _generate_dag_html(dag_struct)
                st.download_button(
                    label="Download DAG as Interactive HTML",
                    data=dag_html, file_name="causal_dag.html", mime="text/html",
                )

        except Exception as e:
            st.warning(f"Could not render DAG graph: {e}")

        # Warnings
        warnings_list = dag_struct.get("warnings", [])
        if warnings_list:
            for w in warnings_list:
                st.warning(w)

        # Analysis text
        if st.session_state.dag_analysis:
            with st.expander("DAG Analysis Details"):
                st.markdown(st.session_state.dag_analysis)
    else:
        st.caption("No DAG generated yet. Choose a method above and generate one.")

    # ── Modify confounders ───────────────────────────────────────────────
    st.divider()
    st.subheader("Modify Confounders (optional)")
    st.caption("Based on the DAG above, you may want to add or remove confounders.")

    updated_confounders = st.multiselect(
        "Updated confounders",
        list(st.session_state.df.columns),
        default=config["confounders"],
    )
    config["confounders"] = updated_confounders

    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back"):
            st.session_state.step = 2
            st.rerun()
    with col2:
        if st.button("Proceed to Assumption Check →", type="primary"):
            st.session_state.step = 4
            st.rerun()


# ─── Step 4: Assumption Check ───────────────────────────────────────────────

elif st.session_state.step == 4:
    st.header("Step 5: Assumption Validation")
    st.info("🤖 **Assumption Checker Agent** validates whether causal inference is justified.")

    config = st.session_state.study_config

    # Prepare data (this is deterministic, no API call — always recompute)
    if st.session_state.df_analysis is None:
        df = st.session_state.df.copy()
        treatment_col_name = config["treatment_col"]
        control_col_name = config["control_col"]
        treatment_mode = config.get("treatment_mode", "Single binary column (0/1)")

        # ── Encode all categorical columns upfront ───────────────────────
        from sklearn.preprocessing import LabelEncoder
        for col in df.columns:
            if df[col].dtype == 'object' or df[col].dtype.name == 'category':
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))

        # ── Build treatment variable ─────────────────────────────────────
        if "Single binary" in treatment_mode:
            df_analysis = df.copy()
            unique_vals = sorted(df_analysis[treatment_col_name].dropna().unique())
            if set(unique_vals).issubset({0, 1, 0.0, 1.0}):
                df_analysis["treatment"] = df_analysis[treatment_col_name].astype(int)
            else:
                # Numeric but not 0/1 — treat > 0 as treated
                df_analysis["treatment"] = (df_analysis[treatment_col_name] > 0).astype(int)
        else:
            # Two separate columns: keep patients on one or the other
            has_treatment = df[treatment_col_name] > 0
            has_control = df[control_col_name] > 0
            treatment_only = has_treatment & ~has_control
            control_only = has_control & ~has_treatment
            df_analysis = df[treatment_only | control_only].copy()
            df_analysis["treatment"] = (df_analysis[treatment_col_name] > 0).astype(int)

        # ── Build outcome variable ───────────────────────────────────────
        outcome_def = config["outcome_definition"]
        outcome_raw = df_analysis[config["outcome_col"]]

        if outcome_def == "binary_as_is":
            df_analysis["outcome"] = outcome_raw.astype(int)
        elif outcome_def == "continuous":
            df_analysis["outcome"] = outcome_raw.astype(float)
        elif outcome_def.startswith("gte_"):
            threshold = float(outcome_def.split("_", 1)[1])
            df_analysis["outcome"] = (outcome_raw >= threshold).astype(int)
        elif outcome_def.startswith("eq_"):
            eq_val = float(outcome_def.split("_", 1)[1])
            df_analysis["outcome"] = (outcome_raw == eq_val).astype(int)
        else:
            df_analysis["outcome"] = (outcome_raw >= 1).astype(int)

        # ── Confounders ──────────────────────────────────────────────────
        confounders = [c for c in config["confounders"] if c in df_analysis.columns
                       and c not in ["treatment", "outcome", config["outcome_col"],
                                     treatment_col_name, control_col_name]]

        # ── Validation ───────────────────────────────────────────────────
        if len(df_analysis) == 0:
            if "Two separate" in treatment_mode:
                st.error(
                    f"**No patients remaining after filtering.** "
                    f"With 'Two separate columns' mode, only patients who received "
                    f"exclusively one treatment are kept. "
                    f"Your columns `{treatment_col_name}` and `{control_col_name}` "
                    f"may not have exclusive groups. "
                    f"Try using 'Single binary column' mode instead."
                )
            else:
                st.error(
                    f"**No patients remaining.** "
                    f"Check that `{treatment_col_name}` contains valid data."
                )
            st.stop()

        n_treated = int(df_analysis["treatment"].sum())
        n_control = len(df_analysis) - n_treated
        if n_treated == 0 or n_control == 0:
            st.error(
                f"**Imbalanced groups**: {n_treated} treated, {n_control} control. "
                f"Both groups must have at least 1 patient. "
                f"Check your treatment column — it should have both 0s and 1s "
                f"(or both positive and zero values)."
            )
            st.stop()

        df_analysis = impute_missing(df_analysis, confounders)

        st.session_state.df_analysis = df_analysis
        st.session_state.confounders_final = confounders

        config["n_total"] = len(df_analysis)
        config["n_treated"] = n_treated
        config["n_control"] = n_control
        config["n_confounders"] = len(confounders)

    df_analysis = st.session_state.df_analysis
    confounders = st.session_state.confounders_final

    # Covariate balance plot (deterministic — always show)
    st.subheader("Covariate Balance")
    smd = compute_covariate_balance(df_analysis, "treatment", confounders)
    fig = plot_covariate_balance(smd, config["treatment_name"], config["control_name"])
    st.pyplot(fig)

    st.write(f"**Sample**: {config.get('n_treated', '?')} {config['treatment_name']} vs "
             f"{config.get('n_control', '?')} {config['control_name']} patients")

    # Cached: only call API once
    if st.session_state.assumption_check is None:
        with st.spinner("Assumption Checker Agent is evaluating..."):
            agent = AssumptionCheckerAgent()
            check = agent.check(
                df_analysis, "treatment", "outcome", confounders,
                config["treatment_name"], config["control_name"],
            )
            st.session_state.assumption_check = check

    st.markdown(st.session_state.assumption_check)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back"):
            st.session_state.step = 3
            st.rerun()
    with col2:
        if st.button("Proceed to Estimation →", type="primary"):
            st.session_state.step = 5
            st.rerun()


# ─── Step 5: Estimation ─────────────────────────────────────────────────────

elif st.session_state.step == 5:
    st.header("Step 6: Causal Effect Estimation")
    st.info("🤖 **Estimator Agent** runs multiple causal methods and interprets results.")

    config = st.session_state.study_config
    df_analysis = st.session_state.df_analysis
    confounders = st.session_state.confounders_final

    # Cached: only run estimation once
    if st.session_state.ate_results is None:
        # Outcome is already prepared in df_analysis["outcome"] from the assumption step
        outcome_label = config["outcome_name"]
        analyses_to_run = [(outcome_label, None)]

        all_results = {}
        for outcome_label, _ in analyses_to_run:

            with st.spinner(f"Estimator Agent running: {outcome_label}..."):
                agent = EstimatorAgent()
                ate, hte, refutations, interpretation, cf_model = agent.run_and_interpret(
                    df_analysis, "treatment", "outcome", confounders,
                    config["treatment_name"], config["control_name"], outcome_label,
                    dag_structure=st.session_state.dag_structure,
                )
                all_results[outcome_label] = {
                    "ate": ate, "hte": hte,
                    "refutations": refutations, "interpretation": interpretation,
                }

                # Save model artifacts for the doctor what-if app
                if cf_model is not None:
                    try:
                        save_path = save_model_artifacts(
                            cf_model, confounders, "treatment", "outcome",
                            config["treatment_name"], config["control_name"],
                            outcome_label, ate, hte, df_analysis,
                        )
                        st.success(f"Model saved to `{save_path}/` for the doctor what-if app.")
                    except Exception as e:
                        st.warning(f"Could not save model: {e}")

        st.session_state.ate_results = all_results

    # Display cached results
    for outcome_label, res in st.session_state.ate_results.items():
        st.subheader(f"Analysis: {outcome_label}")
        ate = res["ate"]
        hte = res["hte"]

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Sample Size", f"{len(df_analysis)} patients")
            for method, value in ate.items():
                st.metric(f"ATE ({method})", value)
        with col2:
            if isinstance(hte, dict) and "error" not in hte:
                st.metric("Causal Forest ATE", hte["ate"])
                st.metric("95% CI", f"[{hte['ci_lower']}, {hte['ci_upper']}]")

        if isinstance(hte, dict) and "error" not in hte:
            try:
                fig = plot_results(ate, hte, outcome_label)
                st.pyplot(fig)
            except Exception as e:
                st.warning(f"Could not generate plot: {e}")

        st.subheader("AI Interpretation")
        st.markdown(res["interpretation"])
        st.divider()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back"):
            st.session_state.step = 4
            st.rerun()
    with col2:
        if st.button("Proceed to Report →", type="primary"):
            st.session_state.step = 6
            st.rerun()


# ─── Step 6: Final Report ───────────────────────────────────────────────────

elif st.session_state.step == 6:
    st.header("Step 7: Final Report")
    st.info("🤖 **Reporter Agent** compiles everything into a comprehensive report.")

    config = st.session_state.study_config

    # ── Optional: Literature Review ──────────────────────────────────────
    st.subheader("Literature Review (optional)")
    st.caption("Optionally search PubMed for related studies to include in the report.")

    if st.session_state.literature_review is not None:
        with st.expander("Literature Review Results", expanded=False):
            st.markdown(st.session_state.literature_review)
        st.success("Literature review already completed.")
    else:
        if st.button("Run Literature Review"):
            with st.spinner("Literature Reviewer searching PubMed..."):
                agent = LiteratureReviewerAgent()

                findings = ""
                if st.session_state.ate_results:
                    for outcome, res in st.session_state.ate_results.items():
                        findings += f"{outcome}: ATE = {res['ate']}\n"

                review = agent.review(
                    config["treatment_name"], config["control_name"],
                    config["outcome_name"], findings,
                )
                st.session_state.literature_review = review
                st.rerun()

    st.divider()

    # ── Generate Report ──────────────────────────────────────────────────
    # Cached: only call API once
    if st.session_state.report is None:
        with st.spinner("Reporter Agent generating report..."):
            agent = ReporterAgent()

            estimation_summary = {}
            if st.session_state.ate_results:
                first_key = list(st.session_state.ate_results.keys())[0]
                estimation_summary = st.session_state.ate_results[first_key]

            report = agent.generate_report(
                study_config=config,
                data_profile=st.session_state.data_profile,
                dag_analysis=st.session_state.dag_analysis or "Not available",
                assumption_check=st.session_state.assumption_check or "Not available",
                estimation_results=estimation_summary,
                literature_review=st.session_state.literature_review or "Not included",
            )
            st.session_state.report = report

    st.markdown(st.session_state.report)

    # ── Save Model & Download ────────────────────────────────────────────
    st.divider()
    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        st.download_button(
            label="Download Report as Markdown",
            data=st.session_state.report,
            file_name="causal_analysis_report.md",
            mime="text/markdown",
        )
    with col_dl2:
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saved_models"
        )
        if os.path.exists(os.path.join(model_path, "causal_forest.pkl")):
            st.success(f"Causal model saved at `{model_path}/`")
            st.caption("Run the doctor what-if app: `streamlit run app/doctor_app.py`")
        else:
            st.info("No model was saved (HTE estimation may have failed).")

    st.divider()
    if st.button("← Back"):
        st.session_state.step = 5
        st.rerun()

    if st.button("Start New Analysis"):
        for key in defaults:
            st.session_state[key] = defaults[key]
        st.rerun()
