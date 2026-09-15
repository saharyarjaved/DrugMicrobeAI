import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

TRAIN = "data/processed/train.csv"
TEST = "data/processed/test.csv"

OUT = "results/degree_popularity_baselines.csv"


# ============================================================
# Load data
# ============================================================

train = pd.read_csv(TRAIN)
test = pd.read_csv(TEST)

train_pos = train[
    train["label"] == 1
].copy()


# ============================================================
# Training-only degrees
# ============================================================

drug_degree = (
    train_pos
    .groupby("drug_id")
    .size()
    .to_dict()
)

microbe_degree = (
    train_pos
    .groupby("microbe_id")
    .size()
    .to_dict()
)


test["drug_degree"] = (
    test["drug_id"]
    .map(drug_degree)
    .fillna(0)
)

test["microbe_degree"] = (
    test["microbe_id"]
    .map(microbe_degree)
    .fillna(0)
)

test["combined_degree"] = (
    test["drug_degree"]
    + test["microbe_degree"]
)


# ============================================================
# Evaluate one score
# ============================================================

def evaluate(name, score):

    y = test["label"].astype(int).values
    score = np.asarray(score, dtype=float)

    # Normalize only for numerical stability in thresholding.
    # Ranking metrics remain unchanged by monotonic scaling.
    if score.max() == score.min():
        normalized = np.zeros_like(score)
    else:
        normalized = (
            score - score.min()
        ) / (
            score.max() - score.min()
        )

    pred = (
        normalized >= 0.5
    ).astype(int)

    roc = roc_auc_score(
        y,
        score,
    )

    ap = average_precision_score(
        y,
        score,
    )

    accuracy = accuracy_score(
        y,
        pred,
    )

    precision = precision_score(
        y,
        pred,
        zero_division=0,
    )

    recall = recall_score(
        y,
        pred,
        zero_division=0,
    )

    f1 = f1_score(
        y,
        pred,
        zero_division=0,
    )

    return {
        "model": name,
        "test_roc_auc": roc,
        "test_pr_auc": ap,
        "test_accuracy_0_5": accuracy,
        "test_precision_0_5": precision,
        "test_recall_0_5": recall,
        "test_f1_0_5": f1,
    }


# ============================================================
# Baselines
# ============================================================

rows = []

rows.append(
    evaluate(
        "Microbe Degree",
        test["microbe_degree"].values,
    )
)

rows.append(
    evaluate(
        "Drug Degree",
        test["drug_degree"].values,
    )
)

rows.append(
    evaluate(
        "Combined Degree",
        test["combined_degree"].values,
    )
)


result = pd.DataFrame(rows)

result = result.sort_values(
    "test_roc_auc",
    ascending=False,
).reset_index(drop=True)


# ============================================================
# Print
# ============================================================

print("=" * 110)
print("LEAKAGE-SAFE DEGREE / POPULARITY BASELINES")
print("=" * 110)

print("\nTraining positive edges:", len(train_pos))
print("Test pairs:", len(test))

print("\n")
print(
    result.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)


# ============================================================
# Save
# ============================================================

result.to_csv(
    OUT,
    index=False,
)

print("\nSaved:")
print(OUT)
