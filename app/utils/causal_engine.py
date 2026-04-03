"""Causal inference engine wrapping DoWhy and EconML."""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import KNNImputer
from sklearn.ensemble import GradientBoostingRegressor
from dowhy import CausalModel
from econml.dml import CausalForestDML
import io
import json
import joblib
import os

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "saved_models")


def save_model_artifacts(cf_model, confounders, treatment_col, outcome_col,
                         treatment_name, control_name, outcome_name,
                         ate_results, hte_results, df_analysis):
    """Save the trained CausalForestDML model and metadata for the doctor app."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    joblib.dump(cf_model, os.path.join(MODELS_DIR, "causal_forest.pkl"))

    # Save column stats for the what-if UI (min, max, mean, median per confounder)
    stats = {}
    for col in confounders:
        stats[col] = {
            "min": float(df_analysis[col].min()),
            "max": float(df_analysis[col].max()),
            "mean": float(df_analysis[col].mean()),
            "median": float(df_analysis[col].median()),
            "std": float(df_analysis[col].std()),
        }

    metadata = {
        "confounders": confounders,
        "treatment_col": treatment_col,
        "outcome_col": outcome_col,
        "treatment_name": treatment_name,
        "control_name": control_name,
        "outcome_name": outcome_name,
        "ate_results": ate_results,
        "hte_results": {k: v for k, v in hte_results.items() if k != "cate"},
        "confounder_stats": stats,
        "n_patients": len(df_analysis),
    }

    with open(os.path.join(MODELS_DIR, "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    return MODELS_DIR


def impute_missing(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """KNN imputation for missing values."""
    df = df.copy()
    if len(df) == 0 or len(columns) == 0:
        return df
    # Only impute columns that actually have missing values
    cols_with_missing = [c for c in columns if df[c].isna().any()]
    if not cols_with_missing:
        return df
    n_neighbors = min(5, len(df) - 1)
    if n_neighbors < 1:
        # Too few samples for KNN — fall back to median imputation
        for c in cols_with_missing:
            df[c] = df[c].fillna(df[c].median())
        return df
    imputer = KNNImputer(n_neighbors=n_neighbors)
    df[columns] = imputer.fit_transform(df[columns])
    return df


def run_pc_algorithm(df, treatment_col, outcome_col, confounders, alpha=0.05):
    """Run the PC algorithm for causal structure learning.

    Returns a DAG structure dict compatible with the app's render_dag().
    """
    from causallearn.search.ConstraintBased.PC import pc

    all_vars = [treatment_col] + confounders + [outcome_col]
    data = df[all_vars].dropna().values
    col_names = all_vars

    cg = pc(data, alpha=alpha, indep_test="fisherz", show_progress=False)

    # Extract edges from the causal graph
    graph_matrix = cg.G.graph  # adjacency matrix
    edges = []
    node_types = {}
    node_types[treatment_col] = "treatment"
    node_types[outcome_col] = "outcome"
    for c in confounders:
        node_types[c] = "confounder"

    n = len(col_names)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # In causal-learn: graph[i,j] = -1 and graph[j,i] = 1 means i -> j
            # graph[i,j] = -1 and graph[j,i] = -1 means i - j (undirected)
            if graph_matrix[i, j] == -1 and graph_matrix[j, i] == 1:
                edges.append({"from": col_names[i], "to": col_names[j]})
            elif graph_matrix[i, j] == -1 and graph_matrix[j, i] == -1:
                # Undirected — add both directions as a convention
                if i < j:
                    edges.append({"from": col_names[i], "to": col_names[j]})

    return {
        "edges": edges,
        "node_types": node_types,
        "warnings": [
            "PC algorithm uses conditional independence tests (Fisher's z). "
            "Edge directions may be partially undetermined (shown as undirected).",
            f"Significance level alpha = {alpha}.",
        ],
    }


def run_ges_algorithm(df, treatment_col, outcome_col, confounders):
    """Run the GES (Greedy Equivalence Search) algorithm for causal structure learning.

    Returns a DAG structure dict compatible with the app's render_dag().
    """
    from causallearn.search.ScoreBased.GES import ges

    all_vars = [treatment_col] + confounders + [outcome_col]
    data = df[all_vars].dropna().values
    col_names = all_vars

    record = ges(data, score_func="local_score_BIC")

    graph_matrix = record["G"].graph
    edges = []
    node_types = {}
    node_types[treatment_col] = "treatment"
    node_types[outcome_col] = "outcome"
    for c in confounders:
        node_types[c] = "confounder"

    n = len(col_names)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if graph_matrix[i, j] == -1 and graph_matrix[j, i] == 1:
                edges.append({"from": col_names[i], "to": col_names[j]})
            elif graph_matrix[i, j] == -1 and graph_matrix[j, i] == -1:
                if i < j:
                    edges.append({"from": col_names[i], "to": col_names[j]})

    return {
        "edges": edges,
        "node_types": node_types,
        "warnings": [
            "GES uses BIC score-based search over equivalence classes. "
            "Some edge directions may be undetermined.",
        ],
    }


def encode_categorical_columns(df, columns):
    """Label-encode categorical (object/category) columns in-place. Returns updated column list."""
    from sklearn.preprocessing import LabelEncoder
    df = df.copy()
    encoded_cols = []
    for col in columns:
        if col not in df.columns:
            continue
        if df[col].dtype == 'object' or df[col].dtype.name == 'category':
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
        encoded_cols.append(col)
    return df, encoded_cols


def dag_to_nx(dag_structure, df_columns=None):
    """Convert the app's DAG structure dict to a networkx DiGraph for DoWhy.

    Only returns a graph if the DAG node names match actual dataframe columns.
    This ensures data-driven DAGs (PC/GES) and manual DAGs work correctly,
    while LLM DAGs with friendly names gracefully fall back to common_causes.
    """
    import networkx as nx

    if dag_structure is None:
        return None

    edges = dag_structure.get("edges", [])
    if not edges:
        return None

    # Collect all node names referenced in edges
    all_nodes = set()
    for edge in edges:
        all_nodes.add(edge.get("from", ""))
        all_nodes.add(edge.get("to", ""))
    all_nodes.discard("")

    # If df_columns provided, check that DAG nodes are actual columns
    if df_columns is not None:
        col_set = set(df_columns)
        nodes_in_data = all_nodes & col_set
        # If most nodes don't match columns, the DAG uses friendly names — skip
        if len(nodes_in_data) < len(all_nodes) * 0.5:
            return None

    G = nx.DiGraph()
    for edge in edges:
        src = edge.get("from", "")
        dst = edge.get("to", "")
        if src and dst:
            G.add_edge(src, dst)

    if len(G.edges) == 0:
        return None

    return G


def dag_to_dot(dag_structure, treatment_col, outcome_col, df_columns=None):
    """Convert the app's DAG structure dict to a DOT string for DoWhy.

    Returns a DOT-format string like 'digraph { X -> Y; Z -> X; Z -> Y; }'
    or None if the DAG can't be converted (e.g. friendly names, missing edges).
    """
    if dag_structure is None:
        return None

    edges = dag_structure.get("edges", [])
    if not edges:
        return None

    # Collect all node names referenced in edges
    all_nodes = set()
    for edge in edges:
        all_nodes.add(edge.get("from", ""))
        all_nodes.add(edge.get("to", ""))
    all_nodes.discard("")

    # If df_columns provided, check that DAG nodes are actual columns
    if df_columns is not None:
        col_set = set(df_columns)
        nodes_in_data = all_nodes & col_set
        if len(nodes_in_data) < len(all_nodes) * 0.5:
            return None

    # Build DOT string
    dot_edges = []
    for edge in edges:
        src = edge.get("from", "")
        dst = edge.get("to", "")
        if src and dst:
            dot_edges.append(f'"{src}" -> "{dst}"')

    if not dot_edges:
        return None

    return "digraph { " + "; ".join(dot_edges) + "; }"


def compute_covariate_balance(df, treatment_col, confounders):
    """Compute Standardized Mean Differences between treatment groups."""
    t1 = df[df[treatment_col] == 1][confounders]
    t0 = df[df[treatment_col] == 0][confounders]
    pooled_std = df[confounders].std()
    pooled_std = pooled_std.replace(0, 1)  # avoid division by zero
    smd = (t1.mean() - t0.mean()) / pooled_std
    return smd.sort_values()


def plot_covariate_balance(smd, treatment_name, control_name):
    """Create a Love plot showing covariate balance."""
    fig, ax = plt.subplots(figsize=(8, max(6, len(smd) * 0.25)))
    colors = ["red" if abs(v) > 0.1 else "steelblue" for v in smd.values]
    ax.barh(range(len(smd)), smd.values, color=colors)
    ax.set_yticks(range(len(smd)))
    ax.set_yticklabels(smd.index, fontsize=8)
    ax.axvline(x=0.1, color="red", linestyle="--", alpha=0.5, label="|SMD|=0.1")
    ax.axvline(x=-0.1, color="red", linestyle="--", alpha=0.5)
    ax.set_xlabel("Standardized Mean Difference")
    ax.set_title(f"Covariate Balance: {treatment_name} vs {control_name}")
    ax.legend()
    plt.tight_layout()
    return fig


def run_ate_estimation(df, treatment_col, outcome_col, confounders, dag_structure=None):
    """Run DoWhy ATE estimation with multiple methods.

    If dag_structure is provided, the DAG is converted to DOT format and passed
    to DoWhy for proper causal identification (backdoor criterion).
    Otherwise, falls back to specifying common_causes directly.
    """
    dot_graph = dag_to_dot(dag_structure, treatment_col, outcome_col,
                           df_columns=list(df.columns))

    if dot_graph:
        model = CausalModel(
            data=df,
            treatment=treatment_col,
            outcome=outcome_col,
            graph=dot_graph,
            proceed_when_unidentifiable=True,
            missing_nodes_as_confounders=True,
        )
    else:
        model = CausalModel(
            data=df,
            treatment=treatment_col,
            outcome=outcome_col,
            common_causes=confounders,
        )
    estimand = model.identify_effect(proceed_when_unidentifiable=True)

    results = {}
    methods = {
        "IPW": "backdoor.propensity_score_weighting",
        "PS Matching": "backdoor.propensity_score_matching",
        "Linear Regression": "backdoor.linear_regression",
    }

    for name, method in methods.items():
        try:
            est = model.estimate_effect(estimand, method_name=method, target_units="ate")
            results[name] = float(round(est.value, 4))
        except Exception as e:
            results[name] = f"Error: {str(e)[:50]}"

    # Refutation on IPW
    refutations = {}
    try:
        est_ipw = model.estimate_effect(
            estimand, method_name="backdoor.propensity_score_weighting", target_units="ate"
        )
        for rname, rmethod, rkwargs in [
            ("Placebo Treatment", "placebo_treatment_refuter",
             {"placebo_type": "permute", "num_simulations": 50}),
            ("Random Common Cause", "random_common_cause", {"num_simulations": 50}),
            ("Data Subset", "data_subset_refuter",
             {"subset_fraction": 0.8, "num_simulations": 50}),
        ]:
            ref = model.refute_estimate(estimand, est_ipw, method_name=rmethod, **rkwargs)
            refutations[rname] = {
                "original": float(round(ref.estimated_effect, 4)),
                "new": float(round(ref.new_effect, 4)),
            }
    except Exception as e:
        refutations["error"] = str(e)[:100]

    return results, refutations


def run_hte_estimation(df, treatment_col, outcome_col, confounders):
    """Run Causal Forest for heterogeneous treatment effects.

    Returns a tuple: (results_dict, fitted_cf_model).
    """
    X = df[confounders].values
    T = df[treatment_col].values
    Y = df[outcome_col].values

    cf = CausalForestDML(
        model_y=GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42),
        model_t=GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42),
        n_estimators=200,
        random_state=42,
    )
    cf.fit(Y, T, X=X)

    cate = cf.effect(X)
    ate = cf.ate(X)
    ate_ci = cf.ate_interval(X, alpha=0.05)
    feat_imp = pd.Series(cf.feature_importances_, index=confounders).sort_values(ascending=False)

    results = {
        "ate": round(float(ate), 4),
        "ci_lower": round(float(ate_ci[0]), 4),
        "ci_upper": round(float(ate_ci[1]), 4),
        "cate": cate.flatten().tolist(),
        "feature_importance": feat_imp.head(10).to_dict(),
    }

    return results, cf


def plot_results(ate_results, hte_results, outcome_name):
    """Create results visualization."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # ATE comparison
    methods = [k for k, v in ate_results.items() if isinstance(v, (int, float))]
    values = [ate_results[m] for m in methods]
    colors = ["coral" if v > 0 else "steelblue" for v in values]
    axes[0].bar(methods, values, color=colors, edgecolor="black")
    axes[0].axhline(y=0, color="black", linewidth=0.5)
    axes[0].set_ylabel("ATE")
    axes[0].set_title(f"{outcome_name}\nATE by Estimator")
    axes[0].tick_params(axis="x", rotation=15)

    # CATE distribution
    cate = np.array(hte_results["cate"])
    axes[1].hist(cate, bins=20, color="coral", edgecolor="black", alpha=0.7)
    axes[1].axvline(x=0, color="black", linestyle="--")
    axes[1].axvline(x=cate.mean(), color="red", linewidth=2, label=f"Mean={cate.mean():.3f}")
    axes[1].set_xlabel("Individual Treatment Effect")
    axes[1].set_title("CATE Distribution")
    axes[1].legend()

    # Feature importance
    feat_imp = hte_results["feature_importance"]
    names = list(feat_imp.keys())[:10]
    vals = list(feat_imp.values())[:10]
    axes[2].barh(range(len(names)), vals, color="coral", edgecolor="black")
    axes[2].set_yticks(range(len(names)))
    axes[2].set_yticklabels(names, fontsize=9)
    axes[2].set_xlabel("Importance")
    axes[2].set_title("Top HTE Drivers")
    axes[2].invert_yaxis()

    plt.suptitle(outcome_name, fontsize=14, fontweight="bold")
    plt.tight_layout()
    return fig
