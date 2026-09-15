import pandas as pd
import numpy as np

INPUT = "results/hierarchical_hagat_test_error_analysis.csv"
OUTPUT = "results/hierarchical_hagat_error_profile.csv"

df = pd.read_csv(INPUT)

print("=" * 100)
print("HIERARCHICAL-HaGAT ERROR PROFILE")
print("=" * 100)

print("\nRows:", len(df))
print("Columns:", df.columns.tolist())

# ------------------------------------------------------------
# Basic error counts
# ------------------------------------------------------------

print("\n" + "-" * 100)
print("ERROR COUNTS")
print("-" * 100)

print(df["error_type"].value_counts().to_string())

# ------------------------------------------------------------
# Probability statistics by error type
# ------------------------------------------------------------

print("\n" + "-" * 100)
print("PROBABILITY BY ERROR TYPE")
print("-" * 100)

prob_summary = (
    df.groupby("error_type")["prob_mean"]
    .agg(["count", "mean", "std", "min", "median", "max"])
    .reset_index()
)

print(prob_summary.to_string(index=False))

# ------------------------------------------------------------
# Difficulty bands
# ------------------------------------------------------------

bins = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
labels = [
    "<0.2",
    "0.2-0.3",
    "0.3-0.4",
    "0.4-0.5",
    "0.5-0.6",
    "0.6-0.7",
    "0.7-0.8",
    ">=0.8",
]

df["probability_band"] = pd.cut(
    df["prob_mean"],
    bins=bins,
    labels=labels,
    include_lowest=True,
    right=False,
)

print("\n" + "-" * 100)
print("PROBABILITY BANDS")
print("-" * 100)

band_counts = df["probability_band"].value_counts(
    sort=False
)

print(band_counts.to_string())

# ------------------------------------------------------------
# Uncertain predictions
# ------------------------------------------------------------

df["distance_from_0_5"] = (
    df["prob_mean"] - 0.5
).abs()

uncertain = (
    df.sort_values("distance_from_0_5")
    .head(25)
)

print("\n" + "-" * 100)
print("25 MOST UNCERTAIN TEST PAIRS")
print("-" * 100)

cols = [
    c for c in [
        "drug_id",
        "microbe_id",
        "label",
        "prob_mean",
        "prob_std",
        "error_type",
    ]
    if c in df.columns
]

print(uncertain[cols].to_string(index=False))

# ------------------------------------------------------------
# High-confidence errors
# ------------------------------------------------------------

print("\n" + "-" * 100)
print("HIGH-CONFIDENCE ERRORS")
print("-" * 100)

fp = df[
    (df["error_type"] == "false_positive")
    & (df["prob_mean"] >= 0.80)
]

fn = df[
    (df["error_type"] == "false_negative")
    & (df["prob_mean"] <= 0.20)
]

print("False positives >= 0.80:", len(fp))
print("False negatives <= 0.20:", len(fn))

# ------------------------------------------------------------
# Seed disagreement
# ------------------------------------------------------------

if "prob_std" in df.columns:

    print("\n" + "-" * 100)
    print("SEED DISAGREEMENT")
    print("-" * 100)

    print(
        df["prob_std"]
        .describe()
        .to_string()
    )

    high_disagreement = (
        df.sort_values("prob_std", ascending=False)
        .head(25)
    )

    print("\n25 PAIRS WITH HIGHEST SEED DISAGREEMENT")

    cols2 = [
        c for c in [
            "drug_id",
            "microbe_id",
            "label",
            "prob_mean",
            "prob_std",
            "error_type",
        ]
        if c in df.columns
    ]

    print(
        high_disagreement[cols2]
        .to_string(index=False)
    )

# ------------------------------------------------------------
# Save enriched profile
# ------------------------------------------------------------

df.to_csv(OUTPUT, index=False)

print("\nSaved:", OUTPUT)
