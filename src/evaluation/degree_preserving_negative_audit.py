import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import ks_2samp, wasserstein_distance, pearsonr

ROOT = Path(__file__).resolve().parents[2]

POSITIVE_PATH = ROOT / "data" / "processed" / "train.csv"
DEGREE_PATH = ROOT / "data" / "processed" / "degree_preserving" / "train.csv"

print("=== DEGREE-PRESERVING NEGATIVE AUDIT ===")

positive = pd.read_csv(POSITIVE_PATH)
degree = pd.read_csv(DEGREE_PATH)

positive = positive[positive["label"] == 1].copy()

degree_pos = degree[degree["label"] == 1].copy()
degree_neg = degree[degree["label"] == 0].copy()

print(f"Canonical positive edges: {len(positive)}")
print(f"Degree-preserving positives: {len(degree_pos)}")
print(f"Degree-preserving negatives: {len(degree_neg)}")

# ---------------------------------------------------------
# Build target degree sequences from canonical positive graph
# ---------------------------------------------------------

drug_target = positive.groupby("drug_id").size()
microbe_target = positive.groupby("microbe_id").size()

# ---------------------------------------------------------
# Degree sequences of generated negatives
# ---------------------------------------------------------

drug_neg = degree_neg.groupby("drug_id").size()
microbe_neg = degree_neg.groupby("microbe_id").size()

drug_neg = drug_neg.reindex(drug_target.index, fill_value=0)
microbe_neg = microbe_neg.reindex(microbe_target.index, fill_value=0)

# ---------------------------------------------------------
# Exact degree validation
# ---------------------------------------------------------

drug_exact = drug_target.equals(drug_neg)
microbe_exact = microbe_target.equals(microbe_neg)

print()
print("=== EXACT DEGREE CHECK ===")
print(f"Drug degree sequence:    {'PASS' if drug_exact else 'FAIL'}")
print(f"Microbe degree sequence: {'PASS' if microbe_exact else 'FAIL'}")

# ---------------------------------------------------------
# Statistical distribution checks
# ---------------------------------------------------------

drug_ks = ks_2samp(
    drug_target.values,
    drug_neg.values
)

microbe_ks = ks_2samp(
    microbe_target.values,
    microbe_neg.values
)

drug_w = wasserstein_distance(
    drug_target.values,
    drug_neg.values
)

microbe_w = wasserstein_distance(
    microbe_target.values,
    microbe_neg.values
)

drug_r, drug_p = pearsonr(
    drug_target.values,
    drug_neg.values
)

microbe_r, microbe_p = pearsonr(
    microbe_target.values,
    microbe_neg.values
)

print()
print("=== DEGREE DISTRIBUTION ===")

print(f"Drug KS statistic:       {drug_ks.statistic:.10f}")
print(f"Drug KS p-value:         {drug_ks.pvalue:.10g}")
print(f"Drug Wasserstein:        {drug_w:.10f}")
print(f"Drug Pearson r:          {drug_r:.10f}")
print(f"Drug Pearson p-value:    {drug_p:.10g}")

print()

print(f"Microbe KS statistic:     {microbe_ks.statistic:.10f}")
print(f"Microbe KS p-value:       {microbe_ks.pvalue:.10g}")
print(f"Microbe Wasserstein:      {microbe_w:.10f}")
print(f"Microbe Pearson r:        {microbe_r:.10f}")
print(f"Microbe Pearson p-value:  {microbe_p:.10g}")

# ---------------------------------------------------------
# Duplicate checks
# ---------------------------------------------------------

neg_pairs = set(zip(
    degree_neg["drug_id"],
    degree_neg["microbe_id"]
))

positive_pairs = set(zip(
    positive["drug_id"],
    positive["microbe_id"]
))

duplicate_count = len(degree_neg) - len(neg_pairs)
leakage_count = len(neg_pairs & positive_pairs)

print()
print("=== EDGE INTEGRITY ===")
print(f"Duplicate negative edges: {duplicate_count}")
print(f"Known-positive leakage:   {leakage_count}")

# ---------------------------------------------------------
# Node coverage
# ---------------------------------------------------------

all_drugs = set(positive["drug_id"])
all_microbes = set(positive["microbe_id"])

negative_drugs = set(degree_neg["drug_id"])
negative_microbes = set(degree_neg["microbe_id"])

print()
print("=== NODE COVERAGE ===")
print(
    f"Drugs with negative edges: "
    f"{len(negative_drugs)}/{len(all_drugs)}"
)

print(
    f"Microbes with negative edges: "
    f"{len(negative_microbes)}/{len(all_microbes)}"
)

# ---------------------------------------------------------
# Edge overlap with canonical random negatives
# ---------------------------------------------------------

canonical_neg = set(zip(
    pd.read_csv(POSITIVE_PATH)
    .query("label == 0")["drug_id"],
    pd.read_csv(POSITIVE_PATH)
    .query("label == 0")["microbe_id"]
))

overlap = len(neg_pairs & canonical_neg)

print()
print("=== COMPARISON WITH RANDOM NEGATIVES ===")
print(f"Overlap with canonical random negatives: {overlap}")
print(
    f"Overlap percentage: "
    f"{100 * overlap / len(neg_pairs):.4f}%"
)

# ---------------------------------------------------------
# Degree summary
# ---------------------------------------------------------

print()
print("=== DEGREE SUMMARY ===")

print(
    f"Drug target total degree: "
    f"{drug_target.sum()}"
)

print(
    f"Drug negative total degree: "
    f"{drug_neg.sum()}"
)

print(
    f"Microbe target total degree: "
    f"{microbe_target.sum()}"
)

print(
    f"Microbe negative total degree: "
    f"{microbe_neg.sum()}"
)

# ---------------------------------------------------------
# Final status
# ---------------------------------------------------------

passed = (
    drug_exact
    and microbe_exact
    and duplicate_count == 0
    and leakage_count == 0
    and len(degree_neg) == len(positive)
)

print()
print("=" * 60)

if passed:
    print("AUDIT STATUS: PASS")
else:
    print("AUDIT STATUS: FAIL")

print("=" * 60)
