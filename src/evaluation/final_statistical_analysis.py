import os
import pandas as pd
import numpy as np
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests


INPUT = "results/canonical_5seed_model_metrics.csv"
OUTPUT = "results/final_statistical_comparison.csv"
PAIRED_OUTPUT = "results/final_paired_tests.csv"


df = pd.read_csv(INPUT)

EXPECTED_MODELS = [
    "GCN",
    "GAT",
    "HetGAT",
    "Hierarchical-HaGAT",
    "H-HaGAT - Relation Attention",
    "H-HaGAT - Second MP",
]

METRICS = [
    ("test_roc_auc", "ROC-AUC"),
    ("test_pr_auc", "PR-AUC"),
    ("test_f1_0_5", "F1@0.50"),
    ("test_f1_val", "F1@Val"),
]


# ============================================================
# 1. Validate canonical dataset
# ============================================================

for model in EXPECTED_MODELS:
    sub = df[df["model"] == model]

    if len(sub) != 5:
        raise RuntimeError(
            f"{model}: expected 5 seeds, found {len(sub)}"
        )

    seeds = set(sub["seed"].astype(int))
    if seeds != {42, 52, 62, 72, 82}:
        raise RuntimeError(
            f"{model}: wrong seeds {sorted(seeds)}"
        )

if df.duplicated(["model", "seed"]).any():
    raise RuntimeError("Duplicate model/seed rows detected.")


# ============================================================
# 2. Mean +/- sample SD
# ============================================================

summary_rows = []

for model in EXPECTED_MODELS:
    sub = df[df["model"] == model]

    row = {"model": model, "n_seeds": len(sub)}

    for col, label in METRICS:
        values = sub[col].astype(float)

        row[f"{col}_mean"] = values.mean()
        row[f"{col}_sd"] = values.std(ddof=1)

    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

summary.to_csv(OUTPUT, index=False)


# ============================================================
# 3. Paired tests
#    Hierarchical-HaGAT vs every other model
# ============================================================

target = "Hierarchical-HaGAT"
comparators = [
    "GCN",
    "GAT",
    "HetGAT",
    "H-HaGAT - Relation Attention",
    "H-HaGAT - Second MP",
]

paired_rows = []

for comparator in comparators:
    target_df = (
        df[df["model"] == target]
        .set_index("seed")
        .sort_index()
    )

    comp_df = (
        df[df["model"] == comparator]
        .set_index("seed")
        .sort_index()
    )

    for col, label in METRICS:

        a = target_df[col].astype(float).values
        b = comp_df[col].astype(float).values

        diff = a - b

        mean_diff = diff.mean()
        sd_diff = diff.std(ddof=1)

        t_stat, p_value = ttest_rel(a, b)

        # Cohen's dz for paired samples
        if sd_diff == 0:
            cohens_dz = np.nan
        else:
            cohens_dz = mean_diff / sd_diff

        paired_rows.append({
            "target": target,
            "comparison": comparator,
            "metric": label,
            "metric_column": col,
            "target_mean": a.mean(),
            "comparison_mean": b.mean(),
            "mean_difference": mean_diff,
            "difference_sd": sd_diff,
            "t_statistic": t_stat,
            "p_value_raw": p_value,
            "cohens_dz": cohens_dz,
            "n": len(a),
        })


paired = pd.DataFrame(paired_rows)


# ============================================================
# 4. Holm correction across all 20 comparisons
# ============================================================

reject, p_holm, _, _ = multipletests(
    paired["p_value_raw"].values,
    alpha=0.05,
    method="holm",
)

paired["p_value_holm"] = p_holm
paired["significant_holm_0.05"] = reject


# ============================================================
# 5. Direction
# ============================================================

paired["direction"] = np.where(
    paired["mean_difference"] > 0,
    "Hierarchical-HaGAT higher",
    np.where(
        paired["mean_difference"] < 0,
        "Hierarchical-HaGAT lower",
        "Equal",
    ),
)


paired.to_csv(PAIRED_OUTPUT, index=False)


# ============================================================
# 6. Console report
# ============================================================

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", None)
pd.set_option("display.precision", 6)

print("=" * 100)
print("FINAL 5-SEED SUMMARY")
print("=" * 100)

for _, r in summary.iterrows():
    print(f"\n{r['model']}")
    print(f"  ROC-AUC : {r['test_roc_auc_mean']:.6f} +/- {r['test_roc_auc_sd']:.6f}")
    print(f"  PR-AUC  : {r['test_pr_auc_mean']:.6f} +/- {r['test_pr_auc_sd']:.6f}")
    print(f"  F1@0.50 : {r['test_f1_0_5_mean']:.6f} +/- {r['test_f1_0_5_sd']:.6f}")
    print(f"  F1@Val  : {r['test_f1_val_mean']:.6f} +/- {r['test_f1_val_sd']:.6f}")


print("\n" + "=" * 100)
print("HIERARCHICAL-HaGAT PAIRED COMPARISONS")
print("=" * 100)

print(
    paired[
        [
            "comparison",
            "metric",
            "mean_difference",
            "t_statistic",
            "p_value_raw",
            "p_value_holm",
            "cohens_dz",
            "direction",
            "significant_holm_0.05",
        ]
    ].to_string(index=False)
)


print("\n" + "=" * 100)
print("OUTPUT FILES")
print("=" * 100)
print(OUTPUT)
print(PAIRED_OUTPUT)
