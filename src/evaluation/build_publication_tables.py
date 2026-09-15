import pandas as pd
import numpy as np


# ============================================================
# INPUTS
# ============================================================

METRICS = "results/canonical_5seed_model_metrics.csv"
STATS = "results/final_paired_tests.csv"
DEGREE = "results/degree_robustness_sensitivity.csv"
ERRORS = "results/hierarchical_hagat_error_profile.csv"


metrics = pd.read_csv(METRICS)
stats = pd.read_csv(STATS)
degree = pd.read_csv(DEGREE)
errors = pd.read_csv(ERRORS)


# ============================================================
# TABLE 1 — MAIN MODEL COMPARISON
# ============================================================

summary = (
    metrics
    .groupby("model")
    .agg(
        ROC_AUC_mean=("test_roc_auc", "mean"),
        ROC_AUC_sd=("test_roc_auc", "std"),
        PRAUC_mean=("test_pr_auc", "mean"),
        PRAUC_sd=("test_pr_auc", "std"),
        F1_050_mean=("test_f1_0_5", "mean"),
        F1_050_sd=("test_f1_0_5", "std"),
        F1_val_mean=("test_f1_val", "mean"),
        F1_val_sd=("test_f1_val", "std"),
    )
    .reset_index()
)

summary["ROC-AUC"] = summary.apply(
    lambda r: f"{r.ROC_AUC_mean:.4f} ± {r.ROC_AUC_sd:.4f}",
    axis=1,
)

summary["PR-AUC"] = summary.apply(
    lambda r: f"{r.PRAUC_mean:.4f} ± {r.PRAUC_sd:.4f}",
    axis=1,
)

summary["F1@0.50"] = summary.apply(
    lambda r: f"{r.F1_050_mean:.4f} ± {r.F1_050_sd:.4f}",
    axis=1,
)

summary["F1@Val"] = summary.apply(
    lambda r: f"{r.F1_val_mean:.4f} ± {r.F1_val_sd:.4f}",
    axis=1,
)

table1 = summary[
    [
        "model",
        "ROC-AUC",
        "PR-AUC",
        "F1@0.50",
        "F1@Val",
    ]
].copy()

table1.to_csv(
    "results/publication_table_1_model_comparison.csv",
    index=False,
)


# ============================================================
# TABLE 2 — ABLATION
# ============================================================

ablation_names = [
    "Hierarchical-HaGAT",
    "H-HaGAT - Relation Attention",
    "H-HaGAT - Second MP",
]

table2 = summary[
    summary["model"].isin(ablation_names)
].copy()

table2 = table2[
    [
        "model",
        "ROC-AUC",
        "PR-AUC",
        "F1@0.50",
        "F1@Val",
    ]
]

table2.to_csv(
    "results/publication_table_2_ablation.csv",
    index=False,
)


# ============================================================
# TABLE 3 — STATISTICAL COMPARISONS
# ============================================================

table3 = stats[
    [
        "comparison",
        "metric",
        "mean_difference",
        "p_value_raw",
        "p_value_holm",
        "cohens_dz",
        "significant_holm_0.05",
    ]
].copy()

table3["mean_difference"] = table3["mean_difference"].round(6)
table3["p_value_raw"] = table3["p_value_raw"].round(6)
table3["p_value_holm"] = table3["p_value_holm"].round(6)
table3["cohens_dz"] = table3["cohens_dz"].round(3)

table3.to_csv(
    "results/publication_table_3_statistics.csv",
    index=False,
)


# ============================================================
# TABLE 4 — DEGREE ROBUSTNESS
# ============================================================

# Keep the strongest interpretable analyses.
# We intentionally do NOT emphasize overall-error p=0.0448,
# because its significance is not stable after sensitivity filtering.

keep = degree[
    (
        degree["outcome"] == "false_negative"
    )
    |
    (
        degree["outcome"] == "false_positive"
    )
].copy()

keep = keep[
    keep["predictor"].isin(
        [
            "log_microbe_degree",
            "log_drug_degree",
        ]
    )
]

keep = keep[
    keep["analysis"].isin(
        [
            "Full log1p degree",
            "Exclude top 1% both",
        ]
    )
]

keep["odds_ratio"] = keep["odds_ratio"].round(4)
keep["or_low_95"] = keep["or_low_95"].round(4)
keep["or_high_95"] = keep["or_high_95"].round(4)
keep["p_value"] = keep["p_value"].round(8)

table4 = keep[
    [
        "analysis",
        "outcome",
        "predictor",
        "odds_ratio",
        "or_low_95",
        "or_high_95",
        "p_value",
    ]
].copy()

table4.to_csv(
    "results/publication_table_4_degree_analysis.csv",
    index=False,
)


# ============================================================
# TABLE 5 — PRINCIPAL ERRORS
# ============================================================

error_cases = (
    errors[
        errors["error_type"] != "correct"
    ]
    .sort_values(
        ["error_type", "distance_from_0.50"]
    )
)

table5 = error_cases[
    [
        "drug_id",
        "drug_name",
        "microbe_id",
        "microbe_name",
        "true_label",
        "prob_mean",
        "prob_std",
        "prediction_consistency",
        "error_type",
    ]
].copy()

table5.head(50).to_csv(
    "results/publication_table_5_error_cases.csv",
    index=False,
)


# ============================================================
# PRINT
# ============================================================

print("=" * 100)
print("PUBLICATION TABLE PACKAGE")
print("=" * 100)

print("\nTABLE 1 — MAIN MODEL COMPARISON")
print(table1.to_string(index=False))

print("\nTABLE 2 — ABLATION")
print(table2.to_string(index=False))

print("\nTABLE 3 — STATISTICS")
print(table3.to_string(index=False))

print("\nTABLE 4 — DEGREE ANALYSIS")
print(table4.to_string(index=False))

print("\nTABLE 5 — FIRST 50 ERROR CASES")
print(table5.head(20).to_string(index=False))

print("\nSaved:")
print("results/publication_table_1_model_comparison.csv")
print("results/publication_table_2_ablation.csv")
print("results/publication_table_3_statistics.csv")
print("results/publication_table_4_degree_analysis.csv")
print("results/publication_table_5_error_cases.csv")
