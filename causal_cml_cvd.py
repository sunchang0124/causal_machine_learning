"""
Causal ML Analysis: Effect of Dasatinib vs Imatinib on CVD Risk in CML Patients

Libraries:
- DoWhy: Principled 4-step causal inference (Model -> Identify -> Estimate -> Refute)
- EconML: Heterogeneous treatment effect estimation (Causal Forest)

Usage:
    source venv/bin/activate
    python causal_cml_cvd.py
"""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import KNNImputer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
import shap

from dowhy import CausalModel
from econml.dml import CausalForestDML

sns.set_style('whitegrid')


# =============================================================================
# 1. Load & Preprocess Data
# =============================================================================

def load_and_preprocess(filepath):
    """Load data, define treatment groups, impute missing values."""
    df = pd.read_csv(filepath)
    print(f"Loaded dataset: {df.shape[0]} patients, {df.shape[1]} features")
    print(f"CVD label distribution:\n{df['cvd_label'].value_counts().sort_index()}\n")

    # Define treatment: dasatinib-only vs imatinib-only
    has_dasatinib = df['dasatinib_dose'] > 0
    has_imatinib = df['imatinib_dose'] > 0
    dasatinib_only = has_dasatinib & ~has_imatinib
    imatinib_only = has_imatinib & ~has_dasatinib

    print(f"Dasatinib only: {dasatinib_only.sum()} | Imatinib only: {imatinib_only.sum()}")
    print(f"Both (excluded): {(has_dasatinib & has_imatinib).sum()} | "
          f"Neither (excluded): {(~has_dasatinib & ~has_imatinib).sum()}")

    df_causal = df[dasatinib_only | imatinib_only].copy()
    df_causal['treatment'] = (df_causal['dasatinib_dose'] > 0).astype(int)

    # Outcomes
    df_causal['outcome_treatment_cvd'] = (df_causal['cvd_label'] == 2).astype(int)
    df_causal['outcome_any_cvd'] = (df_causal['cvd_label'] >= 1).astype(int)

    # Confounders
    drop_cols = ['subject_id', 'cvd_label', 'treatment', 'outcome_treatment_cvd',
                 'outcome_any_cvd', 'dasatinib_dose', 'imatinib_dose', 'nilotinib_dose',
                 'others_dose', 'ponatinib_dose', 'ruxolitinib_dose']
    confounders = [c for c in df_causal.columns if c not in drop_cols]

    # KNN imputation
    imputer = KNNImputer(n_neighbors=5)
    df_causal[confounders] = imputer.fit_transform(df_causal[confounders])

    print(f"\nFinal dataset: {len(df_causal)} patients")
    print(f"Treatment: {df_causal['treatment'].sum()} dasatinib, "
          f"{(1 - df_causal['treatment']).sum()} imatinib")
    print(f"Confounders: {len(confounders)}\n")

    return df_causal, confounders


# =============================================================================
# 2. DoWhy Causal Analysis (4-step pipeline)
# =============================================================================

def run_dowhy_analysis(data, treatment_col, outcome_col, confounder_cols, outcome_name):
    """Run DoWhy: Model -> Identify -> Estimate -> Refute."""
    print(f"{'=' * 60}")
    print(f"CAUSAL ANALYSIS: {outcome_name}")
    print(f"{'=' * 60}")

    # Step 1: Model
    model = CausalModel(
        data=data, treatment=treatment_col,
        outcome=outcome_col, common_causes=confounder_cols
    )

    # Step 2: Identify
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    print(f"\nIdentified Estimand:\n{estimand}")

    # Step 3: Estimate with multiple methods
    results = {}
    for name, method in [
        ('IPW', 'backdoor.propensity_score_weighting'),
        ('PS Matching', 'backdoor.propensity_score_matching'),
        ('Linear Regression', 'backdoor.linear_regression'),
    ]:
        est = model.estimate_effect(estimand, method_name=method, target_units="ate")
        results[name] = est.value
        print(f"{name}: ATE = {est.value:.4f}")

    # Step 4: Refute (using IPW estimate)
    estimate_ipw = model.estimate_effect(
        estimand, method_name="backdoor.propensity_score_weighting", target_units="ate"
    )

    print(f"\nRefutation Tests:")
    for rname, rmethod, rkwargs in [
        ('Placebo Treatment', 'placebo_treatment_refuter',
         {'placebo_type': 'permute', 'num_simulations': 100}),
        ('Random Common Cause', 'random_common_cause', {'num_simulations': 100}),
        ('Data Subset', 'data_subset_refuter',
         {'subset_fraction': 0.8, 'num_simulations': 100}),
    ]:
        ref = model.refute_estimate(estimand, estimate_ipw, method_name=rmethod, **rkwargs)
        print(f"  {rname}: original={ref.estimated_effect:.4f}, new={ref.new_effect:.4f}")

    return results


# =============================================================================
# 3. Heterogeneous Treatment Effects (EconML Causal Forest)
# =============================================================================

def run_hte_analysis(data, outcome_col, confounder_cols, outcome_name):
    """Estimate individualized treatment effects with Causal Forest."""
    print(f"\n{'=' * 60}")
    print(f"HTE ANALYSIS: {outcome_name}")
    print(f"{'=' * 60}")

    X = data[confounder_cols].values
    T = data['treatment'].values
    Y = data[outcome_col].values

    # EconML's DML requires regressors for both nuisance models (even for binary variables)
    # because it works with continuous residuals internally
    cf = CausalForestDML(
        model_y=GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42),
        model_t=GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42),
        n_estimators=200, random_state=42
    )
    cf.fit(Y, T, X=X)

    cate = cf.effect(X)
    ate = cf.ate(X)
    ate_ci = cf.ate_interval(X, alpha=0.05)

    print(f"Causal Forest ATE: {ate:.4f}  95% CI: [{ate_ci[0]:.4f}, {ate_ci[1]:.4f}]")

    feat_imp = pd.Series(cf.feature_importances_, index=confounder_cols).sort_values(ascending=False)
    print(f"Top 5 effect modifiers: {list(feat_imp.head(5).index)}")

    return cate, feat_imp, cf


# =============================================================================
# 4. Visualizations
# =============================================================================

def plot_covariate_balance(data, confounders):
    """Love plot showing covariate balance between treatment groups."""
    d1 = data[data['treatment'] == 1][confounders]
    d0 = data[data['treatment'] == 0][confounders]
    smd = (d1.mean() - d0.mean()) / data[confounders].std()
    smd = smd.sort_values()

    fig, ax = plt.subplots(figsize=(8, 8))
    colors = ['red' if abs(v) > 0.1 else 'steelblue' for v in smd.values]
    ax.barh(range(len(smd)), smd.values, color=colors)
    ax.set_yticks(range(len(smd)))
    ax.set_yticklabels(smd.index, fontsize=8)
    ax.axvline(x=0.1, color='red', linestyle='--', alpha=0.5, label='|SMD|=0.1')
    ax.axvline(x=-0.1, color='red', linestyle='--', alpha=0.5)
    ax.set_xlabel('Standardized Mean Difference')
    ax.set_title('Covariate Balance: Dasatinib vs Imatinib')
    ax.legend()
    plt.tight_layout()
    plt.savefig('01_covariate_balance.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_results(results_a, results_b, cate_a, cate_b, feat_imp_a, feat_imp_b):
    """Main results figure: ATEs, CATE distributions, feature importance."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    for row, (results, cate, feat_imp, label, color) in enumerate([
        (results_a, cate_a, feat_imp_a, 'A: Treatment-Induced CVD', 'coral'),
        (results_b, cate_b, feat_imp_b, 'B: Any CVD', 'steelblue'),
    ]):
        methods = list(results.keys())
        values = [results[m] for m in methods]
        c = ['coral' if v > 0 else 'steelblue' for v in values]
        axes[row, 0].bar(methods, values, color=c, edgecolor='black')
        axes[row, 0].axhline(y=0, color='black', linewidth=0.5)
        axes[row, 0].set_ylabel('ATE')
        axes[row, 0].set_title(f'{label}\nATE by Estimator')
        axes[row, 0].tick_params(axis='x', rotation=15)

        axes[row, 1].hist(cate.flatten(), bins=20, color=color, edgecolor='black', alpha=0.7)
        axes[row, 1].axvline(x=0, color='black', linestyle='--')
        axes[row, 1].axvline(x=cate.mean(), color='red', linewidth=2,
                              label=f'Mean={cate.mean():.3f}')
        axes[row, 1].set_xlabel('Individual Treatment Effect')
        axes[row, 1].set_title(f'{label}\nCATE Distribution')
        axes[row, 1].legend()

        top = feat_imp.head(10)
        axes[row, 2].barh(range(len(top)), top.values, color=color, edgecolor='black')
        axes[row, 2].set_yticks(range(len(top)))
        axes[row, 2].set_yticklabels(top.index, fontsize=9)
        axes[row, 2].set_xlabel('Importance')
        axes[row, 2].set_title(f'{label}\nTop HTE Drivers')
        axes[row, 2].invert_yaxis()

    plt.tight_layout()
    plt.savefig('02_causal_results.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_shap(cf_a, cf_b, X_df):
    """SHAP summary plots for both outcomes."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, cf, title in [
        (axes[0], cf_a, 'A: Treatment-Induced CVD'),
        (axes[1], cf_b, 'B: Any CVD'),
    ]:
        plt.sca(ax)
        sv = cf.shap_values(X_df.values)
        shap.summary_plot(sv['Y0']['T0'], X_df, show=False, max_display=15)
        ax.set_title(f'{title}\nSHAP for CATE')

    plt.tight_layout()
    plt.savefig('03_shap_cate.png', dpi=150, bbox_inches='tight')
    plt.close()


# =============================================================================
# Main
# =============================================================================

def main():
    df_causal, confounders = load_and_preprocess('ml_ready_cml_cvd_dataset_all.csv')

    # Covariate balance
    plot_covariate_balance(df_causal, confounders)
    print("Saved: 01_covariate_balance.png\n")

    # DoWhy analyses
    results_a = run_dowhy_analysis(
        df_causal, 'treatment', 'outcome_treatment_cvd', confounders,
        "Treatment-Induced CVD (label=2 vs rest)"
    )
    results_b = run_dowhy_analysis(
        df_causal, 'treatment', 'outcome_any_cvd', confounders,
        "Any CVD (label=1+2 vs 0)"
    )

    # HTE analyses
    cate_a, feat_imp_a, cf_a = run_hte_analysis(
        df_causal, 'outcome_treatment_cvd', confounders, "Treatment-Induced CVD"
    )
    cate_b, feat_imp_b, cf_b = run_hte_analysis(
        df_causal, 'outcome_any_cvd', confounders, "Any CVD"
    )

    # Plots
    plot_results(results_a, results_b, cate_a, cate_b, feat_imp_a, feat_imp_b)
    print("\nSaved: 02_causal_results.png")

    plot_shap(cf_a, cf_b, df_causal[confounders])
    print("Saved: 03_shap_cate.png")

    # Summary table
    summary = pd.DataFrame({
        'Outcome A: Treatment-Induced CVD': results_a,
        'Outcome B: Any CVD': results_b,
    })
    summary.loc['Causal Forest'] = [cate_a.mean(), cate_b.mean()]
    summary.round(4).to_csv('causal_results_summary.csv')

    print(f"\n{'=' * 60}")
    print("SUMMARY: Average Treatment Effect (Dasatinib vs Imatinib)")
    print(f"{'=' * 60}")
    print("Positive = dasatinib increases CVD risk vs imatinib")
    print("Negative = dasatinib decreases CVD risk vs imatinib\n")
    print(summary.round(4).to_string())
    print("\nSaved: causal_results_summary.csv")


if __name__ == '__main__':
    main()
