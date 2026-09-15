import pandas as pd
import numpy as np

INPUT = "results/error_analysis_with_training_degree.csv"

df = pd.read_csv(INPUT)

bins = [-1, 0, 2, 5, 10, 20, 50, np.inf]
labels = ["0", "1-2", "3-5", "6-10", "11-20", "21-50", ">50"]

df["min_degree_bin"] = pd.cut(
    df["min_node_degree"],
    bins=bins,
    labels=labels,
    include_lowest=True,
)

print("=" * 110)
print("POSITIVE VS PSEUDO-NEGATIVE DIFFICULTY BY GRAPH DEGREE")
print("=" * 110)

# Positive test examples
pos = df[df["true_label"] == 1].copy()
neg = df[df["true_label"] == 0].copy()

# ------------------------------------------------------------
# Minimum-node degree
# ------------------------------------------------------------

for label_value, subset in [
    ("POSITIVE TEST PAIRS", pos),
    ("PSEUDO-NEGATIVE TEST PAIRS", neg),
]:
    summary = (
        subset.groupby(
            "min_degree_bin",
            observed=False
        )
        .agg(
            test_pairs=("true_label", "size"),
            mean_probability=("prob_mean", "mean"),
            mean_seed_std=("prob_std", "mean"),
            errors=("error", "sum"),
        )
        .reset_index()
    )

    summary["error_rate_pct"] = (
        summary["errors"]
        / summary["test_pairs"]
        * 100
    )

    print("\n" + "-" * 110)
    print(label_value)
    print("-" * 110)
    print(summary.to_string(index=False))


# ------------------------------------------------------------
# Positive FN rate
# ------------------------------------------------------------

print("\n" + "-" * 110)
print("FALSE-NEGATIVE RATE AMONG POSITIVE TEST PAIRS")
print("-" * 110)

fn = (
    pos.groupby(
        "min_degree_bin",
        observed=False
    )
    .agg(
        positives=("true_label", "size"),
        false_negatives=("false_negative", "sum"),
        mean_probability=("prob_mean", "mean"),
    )
    .reset_index()
)

fn["fn_rate_pct"] = (
    fn["false_negatives"]
    / fn["positives"]
    * 100
)

print(fn.to_string(index=False))


# ------------------------------------------------------------
# Negative FP rate
# ------------------------------------------------------------

print("\n" + "-" * 110)
print("FALSE-POSITIVE RATE AMONG PSEUDO-NEGATIVE TEST PAIRS")
print("-" * 110)

fp = (
    neg.groupby(
        "min_degree_bin",
        observed=False
    )
    .agg(
        negatives=("true_label", "size"),
        false_positives=("false_positive", "sum"),
        mean_probability=("prob_mean", "mean"),
    )
    .reset_index()
)

fp["fp_rate_pct"] = (
    fp["false_positives"]
    / fp["negatives"]
    * 100
)

print(fp.to_string(index=False))


# ------------------------------------------------------------
# Drug degree
# ------------------------------------------------------------

print("\n" + "-" * 110)
print("DRUG DEGREE: POSITIVE VS PSEUDO-NEGATIVE")
print("-" * 110)

drug = df.copy()

drug["drug_degree_bin"] = pd.cut(
    drug["drug_train_degree"],
    bins=bins,
    labels=labels,
    include_lowest=True,
)

drug_result = (
    drug.groupby(
        ["drug_degree_bin", "true_label"],
        observed=False
    )
    .agg(
        test_pairs=("true_label", "size"),
        mean_probability=("prob_mean", "mean"),
        errors=("error", "sum"),
    )
    .reset_index()
)

drug_result["error_rate_pct"] = (
    drug_result["errors"]
    / drug_result["test_pairs"]
    * 100
)

print(drug_result.to_string(index=False))


# ------------------------------------------------------------
# Microbe degree
# ------------------------------------------------------------

print("\n" + "-" * 110)
print("MICROBE DEGREE: POSITIVE VS PSEUDO-NEGATIVE")
print("-" * 110)

microbe = df.copy()

microbe["microbe_degree_bin"] = pd.cut(
    microbe["microbe_train_degree"],
    bins=bins,
    labels=labels,
    include_lowest=True,
)

microbe_result = (
    microbe.groupby(
        ["microbe_degree_bin", "true_label"],
        observed=False
    )
    .agg(
        test_pairs=("true_label", "size"),
        mean_probability=("prob_mean", "mean"),
        errors=("error", "sum"),
    )
    .reset_index()
)

microbe_result["error_rate_pct"] = (
    microbe_result["errors"]
    / microbe_result["test_pairs"]
    * 100
)

print(microbe_result.to_string(index=False))


# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

fn.to_csv(
    "results/fn_rate_by_degree.csv",
    index=False
)

fp.to_csv(
    "results/fp_rate_by_degree.csv",
    index=False
)

drug_result.to_csv(
    "results/positive_negative_drug_degree.csv",
    index=False
)

microbe_result.to_csv(
    "results/positive_negative_microbe_degree.csv",
    index=False
)

print("\nSaved degree-stratified positive/negative analyses.")
