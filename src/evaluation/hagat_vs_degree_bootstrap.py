import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

ERROR = "results/hierarchical_hagat_error_profile.csv"
DEGREE = "results/degree_popularity_baselines.csv"

# ------------------------------------------------------------
# Load H-HaGAT aggregate predictions
# ------------------------------------------------------------

hh = pd.read_csv(ERROR)

y = hh["true_label"].astype(int).values
hh_score = hh["prob_mean"].astype(float).values

# ------------------------------------------------------------
# Reconstruct degree baseline score exactly from training graph
# ------------------------------------------------------------

train = pd.read_csv("data/processed/train.csv")

train_pos = train[
    train["label"] == 1
]

drug_degree = (
    train_pos.groupby("drug_id")
    .size()
    .to_dict()
)

microbe_degree = (
    train_pos.groupby("microbe_id")
    .size()
    .to_dict()
)

score_microbe = (
    hh["microbe_id"]
    .map(microbe_degree)
    .fillna(0)
    .astype(float)
    .values
)

score_drug = (
    hh["drug_id"]
    .map(drug_degree)
    .fillna(0)
    .astype(float)
    .values
)

score_combined = score_microbe + score_drug


# ------------------------------------------------------------
# Point estimates
# ------------------------------------------------------------

roc_hh = roc_auc_score(y, hh_score)
ap_hh = average_precision_score(y, hh_score)

roc_degree = roc_auc_score(y, score_combined)
ap_degree = average_precision_score(y, score_combined)

print("=" * 110)
print("HIERARCHICAL-HaGAT VS COMBINED-DEGREE BASELINE")
print("=" * 110)

print(f"\nH-HaGAT ROC-AUC       : {roc_hh:.6f}")
print(f"Combined Degree ROC   : {roc_degree:.6f}")
print(f"ROC-AUC difference    : {roc_hh - roc_degree:.6f}")

print(f"\nH-HaGAT AP            : {ap_hh:.6f}")
print(f"Combined Degree AP    : {ap_degree:.6f}")
print(f"AP difference         : {ap_hh - ap_degree:.6f}")


# ------------------------------------------------------------
# Paired bootstrap
# ------------------------------------------------------------

rng = np.random.default_rng(42)

N_BOOT = 10000
n = len(y)

roc_diffs = np.empty(N_BOOT)
ap_diffs = np.empty(N_BOOT)

for i in range(N_BOOT):

    idx = rng.integers(
        0,
        n,
        size=n,
    )

    y_b = y[idx]

    # Need both classes in bootstrap sample.
    if len(np.unique(y_b)) < 2:
        roc_diffs[i] = np.nan
        ap_diffs[i] = np.nan
        continue

    roc_diffs[i] = (
        roc_auc_score(
            y_b,
            hh_score[idx],
        )
        -
        roc_auc_score(
            y_b,
            score_combined[idx],
        )
    )

    ap_diffs[i] = (
        average_precision_score(
            y_b,
            hh_score[idx],
        )
        -
        average_precision_score(
            y_b,
            score_combined[idx],
        )
    )


roc_diffs = roc_diffs[
    ~np.isnan(roc_diffs)
]

ap_diffs = ap_diffs[
    ~np.isnan(ap_diffs)
]


roc_ci = np.percentile(
    roc_diffs,
    [2.5, 97.5],
)

ap_ci = np.percentile(
    ap_diffs,
    [2.5, 97.5],
)


print("\n" + "-" * 110)
print("PAIRED BOOTSTRAP RESULTS")
print("-" * 110)

print(
    f"ROC-AUC Δ = {roc_hh - roc_degree:.6f}"
)
print(
    f"95% CI     = "
    f"[{roc_ci[0]:.6f}, {roc_ci[1]:.6f}]"
)

print(
    f"\nAP Δ      = {ap_hh - ap_degree:.6f}"
)
print(
    f"95% CI    = "
    f"[{ap_ci[0]:.6f}, {ap_ci[1]:.6f}]"
)

print(
    f"\nBootstrap samples used: "
    f"{len(roc_diffs)}"
)


# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

pd.DataFrame({
    "comparison": [
        "Hierarchical-HaGAT vs Combined Degree"
    ],
    "roc_auc_hagat": [roc_hh],
    "roc_auc_degree": [roc_degree],
    "roc_auc_difference": [
        roc_hh - roc_degree
    ],
    "roc_ci_low": [roc_ci[0]],
    "roc_ci_high": [roc_ci[1]],
    "ap_hagat": [ap_hh],
    "ap_degree": [ap_degree],
    "ap_difference": [
        ap_hh - ap_degree
    ],
    "ap_ci_low": [ap_ci[0]],
    "ap_ci_high": [ap_ci[1]],
    "n": [n],
    "bootstrap_iterations": [N_BOOT],
}).to_csv(
    "results/hagat_vs_degree_bootstrap.csv",
    index=False,
)

print("\nSaved:")
print("results/hagat_vs_degree_bootstrap.csv")
