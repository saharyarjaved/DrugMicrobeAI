import pandas as pd
import numpy as np

TEST = "data/processed/test.csv"
TRAIN = "data/processed/train.csv"
ERROR = "results/hierarchical_hagat_error_profile.csv"

train = pd.read_csv(TRAIN)
test = pd.read_csv(TEST)
err = pd.read_csv(ERROR)

# ------------------------------------------------------------
# Degree is calculated ONLY from training positive graph edges
# ------------------------------------------------------------

train_pos = train[train["label"] == 1].copy()

drug_degree = (
    train_pos.groupby("drug_id")
    .size()
    .rename("drug_train_degree")
)

microbe_degree = (
    train_pos.groupby("microbe_id")
    .size()
    .rename("microbe_train_degree")
)

df = err.copy()

df["drug_train_degree"] = (
    df["drug_id"]
    .map(drug_degree)
    .fillna(0)
    .astype(int)
)

df["microbe_train_degree"] = (
    df["microbe_id"]
    .map(microbe_degree)
    .fillna(0)
    .astype(int)
)

df["combined_train_degree"] = (
    df["drug_train_degree"]
    + df["microbe_train_degree"]
)

df["min_node_degree"] = (
    df[
        ["drug_train_degree", "microbe_train_degree"]
    ].min(axis=1)
)

df["error"] = (
    df["error_type"] != "correct"
).astype(int)

df["false_negative"] = (
    df["error_type"] == "false_negative"
).astype(int)

df["false_positive"] = (
    df["error_type"] == "false_positive"
).astype(int)


print("=" * 110)
print("TRAINING-GRAPH DEGREE VS PREDICTION DIFFICULTY")
print("=" * 110)

print("\nTraining positive edges:", len(train_pos))
print("Test pairs:", len(df))


# ============================================================
# Overall degree statistics
# ============================================================

print("\n" + "-" * 110)
print("NODE DEGREE DISTRIBUTIONS")
print("-" * 110)

print("\nDrug degree:")
print(df["drug_train_degree"].describe().to_string())

print("\nMicrobe degree:")
print(df["microbe_train_degree"].describe().to_string())

print("\nMinimum node degree:")
print(df["min_node_degree"].describe().to_string())


# ============================================================
# Degree bins
# ============================================================

bins = [-1, 0, 2, 5, 10, 20, 50, np.inf]
labels = [
    "0",
    "1-2",
    "3-5",
    "6-10",
    "11-20",
    "21-50",
    ">50",
]

df["min_degree_bin"] = pd.cut(
    df["min_node_degree"],
    bins=bins,
    labels=labels,
    include_lowest=True,
)

# ============================================================
# Error rate by minimum node degree
# ============================================================

degree_summary = (
    df.groupby(
        "min_degree_bin",
        observed=False
    )
    .agg(
        test_pairs=("error", "size"),
        errors=("error", "sum"),
        false_negatives=("false_negative", "sum"),
        false_positives=("false_positive", "sum"),
        mean_probability=("prob_mean", "mean"),
        mean_seed_std=("prob_std", "mean"),
    )
    .reset_index()
)

degree_summary["error_rate_pct"] = (
    degree_summary["errors"]
    / degree_summary["test_pairs"]
    * 100
)

degree_summary["fn_rate_pct"] = (
    degree_summary["false_negatives"]
    / degree_summary["test_pairs"]
    * 100
)

degree_summary["fp_rate_pct"] = (
    degree_summary["false_positives"]
    / degree_summary["test_pairs"]
    * 100
)

print("\n" + "-" * 110)
print("ERROR RATE BY MINIMUM NODE DEGREE")
print("-" * 110)

print(
    degree_summary.to_string(index=False)
)


# ============================================================
# Drug degree bins
# ============================================================

drug_bins = [-1, 0, 2, 5, 10, 20, 50, np.inf]

df["drug_degree_bin"] = pd.cut(
    df["drug_train_degree"],
    bins=drug_bins,
    labels=labels,
    include_lowest=True,
)

drug_summary = (
    df.groupby(
        "drug_degree_bin",
        observed=False
    )
    .agg(
        test_pairs=("error", "size"),
        errors=("error", "sum"),
        false_negatives=("false_negative", "sum"),
        false_positives=("false_positive", "sum"),
    )
    .reset_index()
)

drug_summary["error_rate_pct"] = (
    drug_summary["errors"]
    / drug_summary["test_pairs"]
    * 100
)

print("\n" + "-" * 110)
print("ERROR RATE BY DRUG TRAINING DEGREE")
print("-" * 110)

print(drug_summary.to_string(index=False))


# ============================================================
# Microbe degree bins
# ============================================================

df["microbe_degree_bin"] = pd.cut(
    df["microbe_train_degree"],
    bins=drug_bins,
    labels=labels,
    include_lowest=True,
)

microbe_summary = (
    df.groupby(
        "microbe_degree_bin",
        observed=False
    )
    .agg(
        test_pairs=("error", "size"),
        errors=("error", "sum"),
        false_negatives=("false_negative", "sum"),
        false_positives=("false_positive", "sum"),
    )
    .reset_index()
)

microbe_summary["error_rate_pct"] = (
    microbe_summary["errors"]
    / microbe_summary["test_pairs"]
    * 100
)

print("\n" + "-" * 110)
print("ERROR RATE BY MICROBE TRAINING DEGREE")
print("-" * 110)

print(microbe_summary.to_string(index=False))


# ============================================================
# Compare low-degree vs high-degree pairs
# ============================================================

low = df[df["min_node_degree"] <= 5]
high = df[df["min_node_degree"] > 5]

print("\n" + "-" * 110)
print("LOW-DEGREE VS HIGH-DEGREE")
print("-" * 110)

print(
    f"Low-degree pairs (min degree <=5): "
    f"{len(low)}"
)

print(
    f"  Error rate: "
    f"{low['error'].mean() * 100:.3f}%"
)

print(
    f"High-degree pairs (min degree >5): "
    f"{len(high)}"
)

print(
    f"  Error rate: "
    f"{high['error'].mean() * 100:.3f}%"
)


# ============================================================
# Hardest low-degree pairs
# ============================================================

hard = (
    df.sort_values(
        ["min_node_degree", "distance_from_0.50"]
    )
)

print("\n" + "-" * 110)
print("LOW-DEGREE TEST PAIRS NEAREST TO DECISION BOUNDARY")
print("-" * 110)

cols = [
    "drug_id",
    "drug_name",
    "microbe_id",
    "microbe_name",
    "label",
    "drug_train_degree",
    "microbe_train_degree",
    "min_node_degree",
    "prob_mean",
    "prob_std",
    "error_type",
]

print(
    hard[cols]
    .head(30)
    .to_string(index=False)
)


# ============================================================
# Save
# ============================================================

df.to_csv(
    "results/error_analysis_with_training_degree.csv",
    index=False
)

degree_summary.to_csv(
    "results/error_rate_by_min_node_degree.csv",
    index=False
)

drug_summary.to_csv(
    "results/error_rate_by_drug_degree.csv",
    index=False
)

microbe_summary.to_csv(
    "results/error_rate_by_microbe_degree.csv",
    index=False
)

print("\n" + "=" * 110)
print("SAVED")
print("=" * 110)

print("results/error_analysis_with_training_degree.csv")
print("results/error_rate_by_min_node_degree.csv")
print("results/error_rate_by_drug_degree.csv")
print("results/error_rate_by_microbe_degree.csv")
