"""
CausalTwin: Patient Digital Twin - Clinical Decision Support
A clinician-and-patient-facing app for personalized treatment effect estimation,
what-if scenario exploration, and shared decision-making.
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saved_models"
)

# ─── Page Config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="CausalTwin: Patient Digital Twin",
    layout="wide",
    page_icon="🩺",
    initial_sidebar_state="expanded",
)

# ─── Minimal, safe CSS ──────────────────────────────────────────────────────

st.markdown("""
<style>
    .block-container { max-width: 1100px; padding-top: 1.5rem; }
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 16px;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 4px; }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 20px;
        border-radius: 8px 8px 0 0;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)


# ─── Model Loading ───────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    model_path = os.path.join(MODELS_DIR, "causal_forest.pkl")
    meta_path = os.path.join(MODELS_DIR, "model_metadata.json")
    if not os.path.exists(model_path) or not os.path.exists(meta_path):
        return None, None
    cf_model = joblib.load(model_path)
    with open(meta_path) as f:
        metadata = json.load(f)
    return cf_model, metadata


cf_model, metadata = load_model()


def predict_risk(patient_x, model):
    X = np.array([patient_x])
    ite = float(model.effect(X).flatten()[0])
    try:
        ci = model.effect_interval(X, alpha=0.05)
        ci_lower = float(ci[0].flatten()[0])
        ci_upper = float(ci[1].flatten()[0])
    except Exception:
        ci_lower, ci_upper = None, None
    return ite, ci_lower, ci_upper


def ite_to_risk_pct(ite, baseline_rate):
    risk_control = baseline_rate * 100
    risk_treatment = (baseline_rate + ite) * 100
    return max(0, min(100, risk_control)), max(0, min(100, risk_treatment))


def _make_friendly_label(var_name):
    """Generate a human-readable label from a variable name."""
    label = var_name.replace("_", " ").replace("-", " ")
    # Title-case but keep short words lowercase
    words = label.split()
    return " ".join(w.capitalize() if len(w) > 2 or i == 0 else w for i, w in enumerate(words))


FRIENDLY_LABELS = {}  # populated dynamically from metadata below


def make_risk_comparison_fig(risk_control, risk_treatment, ite, control, treatment, outcome):
    """Polished side-by-side risk comparison chart."""
    fig, ax = plt.subplots(figsize=(7, 4.5))

    labels = [f"Continue\n{control}", f"Switch to\n{treatment}"]
    vals = [risk_control, risk_treatment]
    colors = ["#4393E5", "#10b981" if ite < 0 else "#ef4444"]

    bars = ax.bar(labels, vals, color=colors, width=0.45, edgecolor="white", linewidth=2, zorder=3)

    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                f"{v:.1f}%", ha="center", va="bottom", fontsize=15, fontweight="bold", color="#1e293b")

    ax.set_ylabel("Predicted Risk (%)", fontsize=11, color="#475569")
    ax.set_title(f"{outcome} Risk by Scenario", fontsize=13, fontweight="bold", color="#0f172a", pad=14)
    ax.set_ylim(0, max(vals) * 1.45 + 5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.15, zorder=0)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return fig


def make_ite_comparison_fig(pop_ate, ite, ci_lower, ci_upper, patient_label):
    """Patient ITE vs population ATE chart."""
    fig, ax = plt.subplots(figsize=(7, 4.5))

    labels = ["Population\nAverage", f"{patient_label}"]
    vals = [pop_ate * 100 if isinstance(pop_ate, (int, float)) else 0, ite * 100]
    colors = ["#94a3b8", "#10b981" if ite < 0 else "#ef4444"]

    bars = ax.bar(labels, vals, color=colors, width=0.45, edgecolor="white", linewidth=2, zorder=3)

    if ci_lower is not None:
        ax.errorbar(1, ite * 100,
                     yerr=[[max(0, (ite - ci_lower) * 100)], [max(0, (ci_upper - ite) * 100)]],
                     fmt="none", color="#1e293b", capsize=10, linewidth=2, zorder=4)

    ax.axhline(y=0, color="#94a3b8", linewidth=1, linestyle="--", alpha=0.5)

    for bar, v in zip(bars, vals):
        y_pos = v + 0.4 if v >= 0 else v - 1
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                f"{v:+.1f}%", ha="center", va="bottom" if v >= 0 else "top",
                fontsize=15, fontweight="bold", color="#1e293b")

    ax.set_ylabel("Treatment Effect (%)", fontsize=11, color="#475569")
    ax.set_title("Individual vs Population", fontsize=13, fontweight="bold", color="#0f172a", pad=14)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.15, zorder=0)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return fig


def make_whatif_fig(var_range, ite_curve, ci_lo_curve, ci_hi_curve,
                    current_val, current_ite, var_label, outcome):
    """What-if sensitivity curve."""
    fig, ax = plt.subplots(figsize=(10, 5))

    if ci_lo_curve[0] is not None:
        ax.fill_between(var_range, ci_lo_curve, ci_hi_curve, alpha=0.12,
                        color="#7c3aed", label="95% Confidence Band")

    ax.plot(var_range, ite_curve, color="#7c3aed", linewidth=3, label="Treatment Effect", zorder=3)
    ax.axhline(y=0, color="#6b7280", linewidth=1.2, linestyle="--", alpha=0.5)
    ax.axvline(x=current_val, color="#2563eb", linewidth=2.5, linestyle="--",
               label=f"Current ({current_val:.1f})", alpha=0.7)
    ax.scatter([current_val], [current_ite * 100], color="#2563eb", s=120,
               zorder=5, edgecolors="white", linewidth=2)

    ax.set_xlabel(var_label, fontsize=12, color="#475569")
    ax.set_ylabel(f"Effect on {outcome} Risk (%)", fontsize=12, color="#475569")
    ax.set_title(f"What if {var_label.lower()} changes?",
                 fontsize=14, fontweight="bold", color="#0f172a", pad=14)
    ax.legend(fontsize=10, framealpha=0.9, loc="best")
    ax.grid(True, alpha=0.12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return fig


def make_importance_fig(feat_imp, friendly_labels_map):
    """Feature importance horizontal bar chart."""
    names = list(feat_imp.keys())
    vals = [v * 100 for v in feat_imp.values()]
    display_names = [friendly_labels_map.get(n, n) for n in names]

    fig, ax = plt.subplots(figsize=(8, max(3.5, len(names) * 0.45)))

    colors = ["#6d28d9" if i == 0 else "#8b5cf6" if i < 3 else "#a78bfa"
              for i in range(len(names))]
    bars = ax.barh(range(len(names)), vals, color=colors, height=0.6,
                   edgecolor="white", linewidth=1.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(display_names, fontsize=10.5)
    ax.set_xlabel("Importance (%)", fontsize=11, color="#475569")
    ax.set_title("Which Factors Drive Treatment Effect Variation?",
                 fontsize=13, fontweight="bold", color="#0f172a", pad=14)
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)

    for bar, v in zip(bars, vals):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}%", va="center", fontsize=10, color="#475569")

    plt.tight_layout()
    return fig


# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 🩺 Patient Digital Twin")
    st.caption("CausalTwin Clinical Decision Support")
    st.divider()

    if metadata:
        treatment = metadata["treatment_name"]
        control = metadata["control_name"]
        outcome = metadata["outcome_name"]
        pop_ate = metadata.get("hte_results", {}).get("ate", 0)

        st.markdown(f"**Treatment:** {treatment}")
        st.markdown(f"**Control:** {control}")
        st.markdown(f"**Outcome:** {outcome}")
        st.markdown(f"**Cohort:** {metadata['n_patients']} patients")

        st.divider()
        hte = metadata.get("hte_results", {})
        if hte:
            st.metric("Population ATE", f"{hte.get('ate', 'N/A')}")
            st.caption(f"95% CI: [{hte.get('ci_lower', '?')}, {hte.get('ci_upper', '?')}]")
    else:
        st.error("No model found.")

    st.divider()
    st.caption("Powered by Causal Forest (EconML)")

# ─── Main ────────────────────────────────────────────────────────────────────

if cf_model is None or metadata is None:
    st.error(
        "No saved model found. Run the main CausalTwin analysis first and complete estimation.\n\n"
        "```bash\nstreamlit run app/main.py\n```"
    )
    st.stop()

treatment = metadata["treatment_name"]
control = metadata["control_name"]
outcome = metadata["outcome_name"]
confounders = metadata["confounders"]
stats = metadata["confounder_stats"]
pop_ate = metadata.get("hte_results", {}).get("ate", 0)
baseline_rate = metadata.get("baseline_rate", 0.15)

# Build friendly labels dynamically from confounders
for var in confounders:
    FRIENDLY_LABELS[var] = _make_friendly_label(var)

# ── Header ───────────────────────────────────────────────────────────────────

st.title("🩺 Patient Digital Twin")
st.markdown(
    f"Personalized treatment effect estimation for **{outcome}** — "
    f"comparing **{treatment}** vs **{control}** "
    f"based on **{metadata['n_patients']}** patients"
)
st.divider()

# ═══════════════════════════════════════════════════════════════════════════════
# PATIENT PROFILE
# ═══════════════════════════════════════════════════════════════════════════════

st.subheader("👤 Patient Profile")
st.caption("Enter clinical values. Pre-filled with median values from the study cohort.")

patient_name = st.text_input("Patient name (optional, for display)", value="", placeholder="e.g. John Smith")

patient_values = {}
for var in confounders:
    patient_values[var] = float(stats[var]["median"])

# Build input fields dynamically — group into rows of 3
n_cols = min(3, len(confounders))
is_expanded = len(confounders) <= 10
with st.expander(f"📋 Clinical Variables ({len(confounders)} variables)", expanded=is_expanded):
    cols = st.columns(n_cols)
    for i, var in enumerate(confounders):
        s = stats[var]
        with cols[i % n_cols]:
            label = FRIENDLY_LABELS.get(var, var)
            val = st.number_input(
                label,
                min_value=float(s["min"]),
                max_value=float(s["max"]),
                value=float(s["median"]),
                step=float(max(s["std"] * 0.1, 0.01)),
                format="%.2f",
                help=f"Range: {s['min']:.1f} – {s['max']:.1f} | Mean: {s['mean']:.1f}",
                key=f"input_{var}",
            )
            patient_values[var] = val

patient_x = [patient_values[c] for c in confounders]
patient_label = patient_name if patient_name else "This patient"

# ═══════════════════════════════════════════════════════════════════════════════
# ESTIMATE
# ═══════════════════════════════════════════════════════════════════════════════

st.divider()

if st.button("⚡ Estimate Treatment Effect", type="primary", use_container_width=True):
    ite, ci_lower, ci_upper = predict_risk(patient_x, cf_model)
    st.session_state["ite"] = ite
    st.session_state["ci_lower"] = ci_lower
    st.session_state["ci_upper"] = ci_upper
    st.session_state["patient_x"] = patient_x
    st.session_state["patient_label"] = patient_label

# ═══════════════════════════════════════════════════════════════════════════════
# RESULTS
# ═══════════════════════════════════════════════════════════════════════════════

if "ite" not in st.session_state:
    st.info("👆 Fill in the patient profile above and click **Estimate Treatment Effect** to see results.")
    st.stop()

ite = st.session_state["ite"]
ci_lower = st.session_state["ci_lower"]
ci_upper = st.session_state["ci_upper"]
patient_x = st.session_state["patient_x"]
patient_label = st.session_state["patient_label"]

risk_control, risk_treatment = ite_to_risk_pct(ite, baseline_rate)
risk_diff_pct = abs(ite) * 100

# ── Tabs ─────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Treatment Effect",
    "🔬 What-If Scenarios",
    "👥 Subgroup Insights",
    "💬 Patient Summary",
    "⚠️ Limitations",
])

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 1: Treatment Effect
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with tab1:
    st.subheader(f"📊 Individual Treatment Effect — {patient_label}")

    # Key metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            label=f"Risk with {control}",
            value=f"{risk_control:.1f}%",
            help="Estimated outcome risk if patient continues current treatment",
        )
    with col2:
        st.metric(
            label=f"Risk with {treatment}",
            value=f"{risk_treatment:.1f}%",
            help="Estimated outcome risk if patient switches treatment",
        )
    with col3:
        direction = "reduction" if ite < 0 else "increase"
        st.metric(
            label=f"Risk {direction}",
            value=f"{risk_diff_pct:.1f}%",
            delta=f"{ite:+.4f} raw ITE",
            delta_color="inverse" if ite < 0 else "normal",
        )

    # Confidence
    if ci_lower is not None and ci_upper is not None:
        if ci_lower > 0 and ci_upper > 0:
            st.error(
                f"🔴 **High confidence**: {treatment} consistently **increases** risk. "
                f"95% CI: [{ci_lower:+.4f}, {ci_upper:+.4f}]"
            )
        elif ci_lower < 0 and ci_upper < 0:
            st.success(
                f"🟢 **High confidence**: {treatment} consistently **decreases** risk. "
                f"95% CI: [{ci_lower:+.4f}, {ci_upper:+.4f}]"
            )
        else:
            st.warning(
                f"🟡 **Uncertain**: Effect direction is unclear — CI crosses zero. "
                f"95% CI: [{ci_lower:+.4f}, {ci_upper:+.4f}]"
            )

    # Clinical recommendation
    st.markdown("---")
    st.markdown("##### Clinical Recommendation Signal")

    if ite < -0.05:
        st.success(
            f"✅ **Potential benefit detected.** {treatment} may reduce {outcome} risk "
            f"by ~{risk_diff_pct:.1f}% for {patient_label.lower()}. "
            f"Consider discussing a treatment switch with the patient."
        )
    elif ite > 0.05:
        st.error(
            f"⚠️ **Potential risk detected.** {treatment} may increase {outcome} risk "
            f"by ~{risk_diff_pct:.1f}% for {patient_label.lower()}. "
            f"Continuing {control} may be preferable."
        )
    else:
        st.info(
            f"ℹ️ **Minimal difference.** Estimated effect is small (~{risk_diff_pct:.1f}%). "
            f"Other clinical factors should guide the decision."
        )

    # Charts side by side
    st.markdown("---")
    st.markdown("##### Visual Comparison")

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        fig1 = make_risk_comparison_fig(risk_control, risk_treatment, ite, control, treatment, outcome)
        st.pyplot(fig1)
    with chart_col2:
        fig2 = make_ite_comparison_fig(pop_ate, ite, ci_lower, ci_upper, patient_label)
        st.pyplot(fig2)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 2: What-If Scenarios
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with tab2:
    st.subheader("🔬 What-If Scenario Exploration")
    st.info(
        "**Counterfactual simulation** — test hypothetical changes to see how the treatment "
        "recommendation changes. *\"What if the patient were younger? Would the treatment "
        "recommendation change?\"*"
    )

    whatif_var = st.selectbox(
        "Select a clinical variable to explore",
        confounders,
        index=0,
        key="whatif_select",
    )

    s = stats[whatif_var]
    var_idx = confounders.index(whatif_var)
    var_range = np.linspace(s["min"], s["max"], 25)

    ite_curve = []
    ci_lo_curve = []
    ci_hi_curve = []
    for val in var_range:
        mod_x = list(patient_x)
        mod_x[var_idx] = val
        v_ite, v_ci_lo, v_ci_hi = predict_risk(mod_x, cf_model)
        ite_curve.append(v_ite * 100)
        ci_lo_curve.append(v_ci_lo * 100 if v_ci_lo is not None else None)
        ci_hi_curve.append(v_ci_hi * 100 if v_ci_hi is not None else None)

    friendly_var = FRIENDLY_LABELS.get(whatif_var, whatif_var)
    fig_wif = make_whatif_fig(var_range, ite_curve, ci_lo_curve, ci_hi_curve,
                              patient_values[whatif_var], ite, friendly_var, outcome)
    st.pyplot(fig_wif)

    # Insight text
    low_x = list(patient_x)
    low_x[var_idx] = s["min"]
    high_x = list(patient_x)
    high_x[var_idx] = s["max"]
    low_ite, _, _ = predict_risk(low_x, cf_model)
    high_ite, _, _ = predict_risk(high_x, cf_model)

    if abs(high_ite - low_ite) > 0.02:
        if high_ite > low_ite:
            st.warning(
                f"📈 As **{friendly_var}** increases, {treatment} tends to carry **higher risk**. "
                f"Patients with elevated {friendly_var} may need closer monitoring."
            )
        else:
            st.success(
                f"📉 As **{friendly_var}** increases, {treatment} tends to carry **lower risk**. "
                f"Patients with higher {friendly_var} may benefit more from switching."
            )
    else:
        st.info(
            f"➡️ Changes in **{friendly_var}** have relatively little impact on the treatment decision."
        )

    # Scenario table
    st.markdown("---")
    st.markdown("##### Scenario Comparison Table")

    scenario_vals = [s["min"], s["mean"] - s["std"], s["mean"], s["mean"] + s["std"], s["max"]]
    scenario_labels_list = ["Low", "Below Avg", "Average", "Above Avg", "High"]
    scenario_data = []

    for lbl, val in zip(scenario_labels_list, scenario_vals):
        mod_x = list(patient_x)
        mod_x[var_idx] = val
        s_ite, _, _ = predict_risk(mod_x, cf_model)
        r_ctrl, r_treat = ite_to_risk_pct(s_ite, baseline_rate)
        scenario_data.append({
            "Scenario": lbl,
            friendly_var: f"{val:.1f}",
            f"Risk ({control})": f"{r_ctrl:.1f}%",
            f"Risk ({treatment})": f"{r_treat:.1f}%",
            "Difference": f"{s_ite * 100:+.1f}%",
            "Signal": "🟢 Lower risk" if s_ite < -0.01 else "🔴 Higher risk" if s_ite > 0.01 else "🟡 Similar",
        })

    st.dataframe(pd.DataFrame(scenario_data), use_container_width=True, hide_index=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 3: Subgroup Insights
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with tab3:
    st.subheader("👥 Patient Subgroup Insights")
    st.markdown(
        "The model identifies which patient characteristics drive the most **variation** "
        "in treatment response — helping identify **who benefits most** and **who is most at risk**."
    )

    feat_imp = metadata.get("hte_results", {}).get("feature_importance", {})
    if feat_imp:
        fig_imp = make_importance_fig(feat_imp, FRIENDLY_LABELS)
        st.pyplot(fig_imp)

        top_var_name = list(feat_imp.keys())[0]
        top_var_friendly = FRIENDLY_LABELS.get(top_var_name, top_var_name)

        st.info(
            f"🔑 **Key finding**: **{top_var_friendly}** is the strongest driver of treatment "
            f"effect variation. Patients with different levels of {top_var_friendly} may "
            f"respond very differently to {treatment}."
        )

        with st.expander("What does this mean clinically?"):
            st.markdown(f"""
- Patients with extreme **{top_var_friendly}** values deserve **individualized assessment**
- **{top_var_friendly}** should be a key factor in the treatment decision
- Clinical guidelines could stratify recommendations by **{top_var_friendly}** level
- Use the **What-If tab** to explore how {top_var_friendly} affects this patient's recommendation
            """)
    else:
        st.info("No feature importance data available.")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 4: Patient Summary
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with tab4:
    st.subheader("💬 Patient Communication Summary")
    st.markdown("Use this when discussing treatment options with the patient.")

    st.markdown("---")

    st.markdown(f"#### Summary for {patient_label}")
    st.markdown(
        f"**Current situation:** We are comparing **{treatment}** vs **{control}** "
        f"to understand your risk of **{outcome.lower()}**."
    )

    # Risk table
    summary_df = pd.DataFrame({
        "Scenario": [f"Continue {control}", f"Switch to {treatment}"],
        f"Estimated {outcome} Risk": [f"{risk_control:.1f}%", f"{risk_treatment:.1f}%"],
    })
    st.table(summary_df)

    # Plain language
    st.markdown("##### In plain terms")

    if ite < -0.02:
        st.markdown(
            f"> Based on patients similar to you, switching from **{control}** to "
            f"**{treatment}** may **reduce** your risk of {outcome.lower()} from about "
            f"**{risk_control:.0f}%** to around **{risk_treatment:.0f}%** — "
            f"a **{risk_diff_pct:.0f} percentage point reduction**.\n>\n"
            f"> This suggests that {treatment} could be a better option for you, "
            f"though we should discuss other factors too (side effects, your preferences, overall health)."
        )
    elif ite > 0.02:
        st.markdown(
            f"> Based on patients similar to you, switching from **{control}** to "
            f"**{treatment}** may **increase** your risk of {outcome.lower()} from about "
            f"**{risk_control:.0f}%** to around **{risk_treatment:.0f}%**.\n>\n"
            f"> This suggests that continuing **{control}** may be the safer option. "
            f"We should discuss the full picture including other clinical considerations."
        )
    else:
        st.markdown(
            f"> Based on patients similar to you, the difference in {outcome.lower()} risk "
            f"between **{control}** and **{treatment}** is very small (~{risk_diff_pct:.0f}%).\n>\n"
            f"> Other factors (side effects, convenience, overall health) should guide the "
            f"treatment choice, since the {outcome.lower()} risk appears similar either way."
        )

    st.caption(
        f"*This estimate is based on {metadata['n_patients']} patients with similar conditions. "
        f"It is a statistical estimate, not a guarantee. Your doctor will consider this "
        f"alongside your complete medical history.*"
    )

    st.markdown("---")

    with st.expander("📋 Copy-friendly text for clinical notes"):
        note = (
            f"CausalTwin Assessment - {patient_label}\n"
            f"Treatment comparison: {treatment} vs {control}\n"
            f"Outcome: {outcome}\n"
            f"Estimated ITE: {ite:+.4f}"
        )
        if ci_lower is not None:
            note += f" (95% CI: [{ci_lower:+.4f}, {ci_upper:+.4f}])"
        note += (
            f"\nRisk with {control}: {risk_control:.1f}%\n"
            f"Risk with {treatment}: {risk_treatment:.1f}%\n"
            f"Population ATE: {pop_ate}\n"
            f"Model: CausalForestDML, n={metadata['n_patients']}"
        )
        st.code(note, language="text")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 5: Limitations
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with tab5:
    st.subheader("⚠️ Important Limitations")

    st.warning("**This tool provides estimates, not guarantees.** Clinical judgment must always guide decisions.")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("##### 🔬 Key Assumptions")
        st.markdown("""
- **No unmeasured confounding** — all important factors are included
- **Treatment positivity** — both treatments are plausible for this patient
- **Correct model specification** — the causal structure is appropriate
        """)

        st.markdown("##### 🏥 Clinical Deployment Requires")
        st.markdown("""
- Prospective validation on independent cohorts
- Model calibration assessment
- Regulatory review and approval
- EHR integration
- Ongoing drift monitoring
        """)

    with col_b:
        st.markdown("##### 🚫 What This Tool Does NOT Do")
        st.markdown("""
- Account for patient preferences or quality-of-life
- Consider drug interactions or contraindications
- Replace a physician's clinical judgment
- Provide results from a randomized controlled trial
        """)

        st.markdown("##### ✅ What This Tool DOES Do")
        st.markdown("""
- Estimate individualized treatment effects
- Support shared decision-making conversations
- Identify patient subgroups with different responses
- Enable counterfactual "what-if" exploration
        """)


# ─── Footer ──────────────────────────────────────────────────────────────────

st.divider()
st.caption(
    "CausalTwin: Patient Digital Twin | Causal ML Clinical Decision Support | "
    "For research and educational purposes"
)
