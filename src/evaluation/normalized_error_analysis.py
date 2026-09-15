import pandas as pd
import numpy as np

INPUT = "results/hierarchical_hagat_error_profile.csv"

df = pd.read_csv(INPUT)

print("=" * 110)
print("NORMALIZED ERROR-RATE ANALYSIS")
print("=" * 110)

# ============================================================
# DRUG LEVEL
# ============================================================

drug = (
    df.groupby(
        ["drug_id", "drug_name"],
        dropna=False
    )
    .agg(
        test_pairs=("error_type", "size"),
        errors=("error_type", lambda x: (x != "correct").sum()),
        false_negatives=("error_type", lambda x: (x == "false_negative").sum()),
        false_positives=("error_type", lambda x: (x == "false_positive").sum()),
        mean_probability=("prob_mean", "mean"),
        mean_seed_std=("prob_std", "mean"),
    )
    .reset_index()
)

drug["correct"] = drug["test_pairs"] - drug["errors"]

drug["error_rate"] = (
    drug["errors"] / drug["test_pairs"]
)

drug["false_negative_rate"] = (
    drug["false_negatives"] / drug["test_pairs"]
)

drug["false_positive_rate"] = (
    drug["false_positives"] / drug["test_pairs"]
)

drug["error_rate_pct"] = drug["error_rate"] * 100
drug["false_negative_rate_pct"] = drug["false_negative_rate"] * 100
drug["false_positive_rate_pct"] = drug["false_positive_rate"] * 100


# ============================================================
# MICROBE LEVEL
# ============================================================

microbe = (
    df.groupby(
        ["microbe_id", "microbe_name"],
        dropna=False
    )
    .agg(
        test_pairs=("error_type", "size"),
        errors=("error_type", lambda x: (x != "correct").sum()),
        false_negatives=("error_type", lambda x: (x == "false_negative").sum()),
        false_positives=("error_type", lambda x: (x == "false_positive").sum()),
        mean_probability=("prob_mean", "mean"),
        mean_seed_std=("prob_std", "mean"),
    )
    .reset_index()
)

microbe["correct"] = (
    microbe["test_pairs"] - microbe["errors"]
)

microbe["error_rate"] = (
    microbe["errors"] / microbe["test_pairs"]
)

microbe["false_negative_rate"] = (
    microbe["false_negatives"] / microbe["test_pairs"]
)

microbe["false_positive_rate"] = (
    microbe["false_positives"] / microbe["test_pairs"]
)

microbe["error_rate_pct"] = (
    microbe["error_rate"] * 100
)

microbe["false_negative_rate_pct"] = (
    microbe["false_negative_rate"] * 100
)

microbe["false_positive_rate_pct"] = (
    microbe["false_positive_rate"] * 100
)


# ============================================================
# PRINT OVERALL
# ============================================================

print("\nOVERALL")
print("-" * 110)

print("Total test pairs :", len(df))
print("Correct          :", (df["error_type"] == "correct").sum())
print("Errors           :", (df["error_type"] != "correct").sum())
print("False negatives  :", (df["error_type"] == "false_negative").sum())
print("False positives  :", (df["error_type"] == "false_positive").sum())

print(
    "Overall error rate:",
    round((df["error_type"] != "correct").mean() * 100, 3),
    "%"
)


# ============================================================
# MICROBE: HIGHEST ERROR RATE
# ============================================================

print("\n" + "-" * 110)
print("TOP MICROBES BY ERROR RATE (MINIMUM 5 TEST PAIRS)")
print("-" * 110)

microbe_filtered = microbe[
    microbe["test_pairs"] >= 5
].sort_values(
    ["error_rate", "test_pairs"],
    ascending=[False, False]
)

print(
    microbe_filtered[
        [
            "microbe_id",
            "microbe_name",
            "test_pairs",
            "errors",
            "false_negatives",
            "false_positives",
            "error_rate_pct",
            "false_negative_rate_pct",
            "false_positive_rate_pct",
            "mean_probability",
            "mean_seed_std",
        ]
    ]
    .head(25)
    .to_string(index=False)
)


# ============================================================
# MICROBE: HIGHEST FN RATE
# ============================================================

print("\n" + "-" * 110)
print("TOP MICROBES BY FALSE-NEGATIVE RATE (MINIMUM 5 TEST PAIRS)")
print("-" * 110)

print(
    microbe_filtered.sort_values(
        ["false_negative_rate", "test_pairs"],
        ascending=[False, False]
    )[
        [
            "microbe_id",
            "microbe_name",
            "test_pairs",
            "false_negatives",
            "false_negative_rate_pct",
            "mean_probability",
            "mean_seed_std",
        ]
    ]
    .head(20)
    .to_string(index=False)
)


# ============================================================
# MICROBE: HIGHEST FP RATE
# ============================================================

print("\n" + "-" * 110)
print("TOP MICROBES BY FALSE-POSITIVE RATE (MINIMUM 5 TEST PAIRS)")
print("-" * 110)

print(
    microbe_filtered.sort_values(
        ["false_positive_rate", "test_pairs"],
        ascending=[False, False]
    )[
        [
            "microbe_id",
            "microbe_name",
            "test_pairs",
            "false_positives",
            "false_positive_rate_pct",
            "mean_probability",
            "mean_seed_std",
        ]
    ]
    .head(20)
    .to_string(index=False)
)


# ============================================================
# DRUG: HIGHEST ERROR RATE
# ============================================================

print("\n" + "-" * 110)
print("TOP DRUGS BY ERROR RATE (MINIMUM 5 TEST PAIRS)")
print("-" * 110)

drug_filtered = drug[
    drug["test_pairs"] >= 5
].sort_values(
    ["error_rate", "test_pairs"],
    ascending=[False, False]
)

print(
    drug_filtered[
        [
            "drug_id",
            "drug_name",
            "test_pairs",
            "errors",
            "false_negatives",
            "false_positives",
            "error_rate_pct",
            "false_negative_rate_pct",
            "false_positive_rate_pct",
            "mean_probability",
            "mean_seed_std",
        ]
    ]
    .head(25)
    .to_string(index=False)
)


# ============================================================
# MICROBES WITH HIGH ERROR + HIGH SAMPLE SIZE
# ============================================================

print("\n" + "-" * 110)
print("MICROBES: HIGH ERROR COUNT AND REASONABLE EXPOSURE")
print("-" * 110)

microbe_large = microbe[
    microbe["test_pairs"] >= 10
].sort_values(
    ["errors", "error_rate"],
    ascending=[False, False]
)

print(
    microbe_large[
        [
            "microbe_id",
            "microbe_name",
            "test_pairs",
            "errors",
            "error_rate_pct",
            "false_negatives",
            "false_positives",
        ]
    ]
    .head(25)
    .to_string(index=False)
)


# ============================================================
# SAVE
# ============================================================

drug.to_csv(
    "results/normalized_error_by_drug.csv",
    index=False
)

microbe.to_csv(
    "results/normalized_error_by_microbe.csv",
    index=False
)

print("\n" + "=" * 110)
print("SAVED")
print("=" * 110)
print("results/normalized_error_by_drug.csv")
print("results/normalized_error_by_microbe.csv")
