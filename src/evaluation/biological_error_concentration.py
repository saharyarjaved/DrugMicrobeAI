import pandas as pd

INPUT = "results/hierarchical_hagat_error_profile.csv"

df = pd.read_csv(INPUT)

print("=" * 100)
print("BIOLOGICAL ERROR CONCENTRATION ANALYSIS")
print("=" * 100)

# ============================================================
# Errors only
# ============================================================

errors = df[df["error_type"] != "correct"].copy()

print("\nTotal errors:", len(errors))
print("False negatives:", (errors["error_type"] == "false_negative").sum())
print("False positives:", (errors["error_type"] == "false_positive").sum())


# ============================================================
# 1. Drug-level concentration
# ============================================================

drug_errors = (
    errors.groupby(
        ["drug_id", "drug_name"],
        dropna=False
    )
    .agg(
        total_errors=("error_type", "size"),
        false_negatives=(
            "error_type",
            lambda x: (x == "false_negative").sum()
        ),
        false_positives=(
            "error_type",
            lambda x: (x == "false_positive").sum()
        ),
        mean_probability=("prob_mean", "mean"),
        mean_seed_std=("prob_std", "mean"),
    )
    .reset_index()
    .sort_values(
        ["total_errors", "false_negatives", "false_positives"],
        ascending=False,
    )
)

print("\n" + "-" * 100)
print("TOP DRUGS BY ERROR COUNT")
print("-" * 100)

print(
    drug_errors.head(25).to_string(index=False)
)


# ============================================================
# 2. Microbe-level concentration
# ============================================================

microbe_errors = (
    errors.groupby(
        ["microbe_id", "microbe_name"],
        dropna=False
    )
    .agg(
        total_errors=("error_type", "size"),
        false_negatives=(
            "error_type",
            lambda x: (x == "false_negative").sum()
        ),
        false_positives=(
            "error_type",
            lambda x: (x == "false_positive").sum()
        ),
        mean_probability=("prob_mean", "mean"),
        mean_seed_std=("prob_std", "mean"),
    )
    .reset_index()
    .sort_values(
        ["total_errors", "false_negatives", "false_positives"],
        ascending=False,
    )
)

print("\n" + "-" * 100)
print("TOP MICROBES BY ERROR COUNT")
print("-" * 100)

print(
    microbe_errors.head(25).to_string(index=False)
)


# ============================================================
# 3. Separate FN concentration
# ============================================================

fn = df[df["error_type"] == "false_negative"]

fn_drugs = (
    fn.groupby(["drug_id", "drug_name"], dropna=False)
    .size()
    .reset_index(name="false_negative_count")
    .sort_values("false_negative_count", ascending=False)
)

fn_microbes = (
    fn.groupby(["microbe_id", "microbe_name"], dropna=False)
    .size()
    .reset_index(name="false_negative_count")
    .sort_values("false_negative_count", ascending=False)
)

print("\n" + "-" * 100)
print("TOP FALSE-NEGATIVE DRUGS")
print("-" * 100)
print(fn_drugs.head(15).to_string(index=False))

print("\n" + "-" * 100)
print("TOP FALSE-NEGATIVE MICROBES")
print("-" * 100)
print(fn_microbes.head(15).to_string(index=False))


# ============================================================
# 4. Separate FP concentration
# ============================================================

fp = df[df["error_type"] == "false_positive"]

fp_drugs = (
    fp.groupby(["drug_id", "drug_name"], dropna=False)
    .size()
    .reset_index(name="false_positive_count")
    .sort_values("false_positive_count", ascending=False)
)

fp_microbes = (
    fp.groupby(["microbe_id", "microbe_name"], dropna=False)
    .size()
    .reset_index(name="false_positive_count")
    .sort_values("false_positive_count", ascending=False)
)

print("\n" + "-" * 100)
print("TOP FALSE-POSITIVE DRUGS")
print("-" * 100)
print(fp_drugs.head(15).to_string(index=False))

print("\n" + "-" * 100)
print("TOP FALSE-POSITIVE MICROBES")
print("-" * 100)
print(fp_microbes.head(15).to_string(index=False))


# ============================================================
# 5. Save tables
# ============================================================

drug_errors.to_csv(
    "results/error_concentration_by_drug.csv",
    index=False
)

microbe_errors.to_csv(
    "results/error_concentration_by_microbe.csv",
    index=False
)

fn_drugs.to_csv(
    "results/false_negative_drugs.csv",
    index=False
)

fn_microbes.to_csv(
    "results/false_negative_microbes.csv",
    index=False
)

fp_drugs.to_csv(
    "results/false_positive_drugs.csv",
    index=False
)

fp_microbes.to_csv(
    "results/false_positive_microbes.csv",
    index=False
)

print("\n" + "=" * 100)
print("FILES SAVED")
print("=" * 100)

print("results/error_concentration_by_drug.csv")
print("results/error_concentration_by_microbe.csv")
print("results/false_negative_drugs.csv")
print("results/false_negative_microbes.csv")
print("results/false_positive_drugs.csv")
print("results/false_positive_microbes.csv")
