import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel


RESULTS = "results"


MODEL_PATTERNS = {
    "GCN": "gcn_clean_seed_*_metrics.csv",
    "GAT": "gat_clean_seed_*_metrics.csv",
    "HetGAT": "hagat_clean_seed_*_metrics.csv",
    "Hierarchical-HaGAT": "hierarchical_hagat_clean_seed_*_metrics.csv",
    "H-HaGAT - Relation Attention": "hierarchical_hagat_no_relation_attention_seed_*_metrics.csv",
    "H-HaGAT - Second MP": "hierarchical_hagat_no_second_mp_seed_*_metrics.csv",
}


METRICS = [
    "test_roc_auc",
    "test_pr_auc",
    "test_f1_0.50",
    "test_f1_val_threshold",
]


def seed_from_filename(path):
    m = re.search(r"seed_(\d+)_metrics\.csv$", os.path.basename(path))
    if not m:
        raise ValueError(f"Cannot find seed in filename: {path}")
    return int(m.group(1))


def load_model_files(model_name, pattern):
    paths = sorted(glob.glob(os.path.join(RESULTS, pattern)))

    rows = []

    for path in paths:
        df = pd.read_csv(path)

        if len(df) != 1:
            raise ValueError(
                f"Expected exactly 1 row in {path}, got {len(df)}"
            )

        row = df.iloc[0].to_dict()
        row["seed"] = seed_from_filename(path)
        rows.append(row)

    return pd.DataFrame(rows)


all_data = {}
summary_rows = []

for model_name, pattern in MODEL_PATTERNS.items():
    df = load_model_files(model_name, pattern)

    all_data[model_name] = df

    for metric in METRICS:
        values = df[metric].astype(float).values

        summary_rows.append(
            {
                "model": model_name,
                "metric": metric,
                "n_seeds": len(values),
                "mean": values.mean(),
                "std": values.std(ddof=1),
            }
        )

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    os.path.join(RESULTS, "final_model_comparison_long.csv"),
    index=False,
)


# ============================================================
# Wide paper-style table
# ============================================================

wide_rows = []

for model_name, df in all_data.items():
    row = {"model": model_name}

    for metric in METRICS:
        values = df[metric].astype(float).values

        row[f"{metric}_mean"] = values.mean()
        row[f"{metric}_std"] = values.std(ddof=1)

        row[f"{metric}_formatted"] = (
            f"{values.mean():.4f} +/- {values.std(ddof=1):.4f}"
        )

    wide_rows.append(row)

wide = pd.DataFrame(wide_rows)

wide.to_csv(
    os.path.join(RESULTS, "final_model_comparison_wide.csv"),
    index=False,
)


# ============================================================
# Paired tests
# ============================================================

comparison_pairs = [
    ("Hierarchical-HaGAT", "GCN"),
    ("Hierarchical-HaGAT", "GAT"),
    ("Hierarchical-HaGAT", "HetGAT"),
    (
        "Hierarchical-HaGAT",
        "H-HaGAT - Relation Attention",
    ),
    (
        "Hierarchical-HaGAT",
        "H-HaGAT - Second MP",
    ),
]


stat_rows = []

for model_a, model_b in comparison_pairs:

    a = all_data[model_a].set_index("seed")
    b = all_data[model_b].set_index("seed")

    common_seeds = sorted(
        set(a.index).intersection(b.index)
    )

    for metric in METRICS:

        x = a.loc[common_seeds, metric].astype(float).values
        y = b.loc[common_seeds, metric].astype(float).values

        diff = x - y

        test = ttest_rel(
            x,
            y,
        )

        stat_rows.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "metric": metric,
                "n_pairs": len(common_seeds),
                "mean_a": x.mean(),
                "mean_b": y.mean(),
                "mean_difference_a_minus_b": diff.mean(),
                "std_difference": diff.std(ddof=1),
                "p_value": test.pvalue,
            }
        )

stats = pd.DataFrame(stat_rows)

stats.to_csv(
    os.path.join(
        RESULTS,
        "final_paired_statistics.csv",
    ),
    index=False,
)


# ============================================================
# Console output
# ============================================================

print("=" * 100)
print("FINAL MODEL COMPARISON")
print("=" * 100)

display_columns = [
    "model",
    "test_roc_auc_formatted",
    "test_pr_auc_formatted",
    "test_f1_0.50_formatted",
    "test_f1_val_threshold_formatted",
]

print(
    wide[display_columns].to_string(
        index=False
    )
)

print()
print("=" * 100)
print("PAIRED STATISTICS")
print("=" * 100)

print(
    stats[
        [
            "model_a",
            "model_b",
            "metric",
            "mean_difference_a_minus_b",
            "p_value",
        ]
    ].to_string(index=False)
)

print()
print(
    "Saved: results/final_model_comparison_long.csv"
)
print(
    "Saved: results/final_model_comparison_wide.csv"
)
print(
    "Saved: results/final_paired_statistics.csv"
)
