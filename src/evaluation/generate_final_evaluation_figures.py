import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
    ConfusionMatrixDisplay,
)


INPUT = "results/hierarchical_hagat_test_error_analysis.csv"
OUTDIR = "results/figures"

os.makedirs(OUTDIR, exist_ok=True)

d = pd.read_csv(INPUT)

y = d["true_label"].astype(int).values
p = d["prob_mean"].values
pred = (p >= 0.50).astype(int)


# ============================================================
# ROC CURVE
# ============================================================

fpr, tpr, _ = roc_curve(y, p)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 6))
plt.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {roc_auc:.4f}",
)
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
)
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("Hierarchical-HaGAT ROC curve")
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTDIR}/hierarchical_hagat_roc_curve.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()


# ============================================================
# PRECISION-RECALL CURVE
# ============================================================

pr_precision, pr_recall, _ = precision_recall_curve(y, p)
ap = average_precision_score(y, p)

plt.figure(figsize=(7, 6))
plt.plot(
    pr_recall,
    pr_precision,
    label=f"Average Precision = {ap:.4f}",
)
plt.axhline(
    y.mean(),
    linestyle="--",
    label=f"Baseline = {y.mean():.2f}",
)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Hierarchical-HaGAT precision-recall curve")
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTDIR}/hierarchical_hagat_pr_curve.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()


# ============================================================
# CALIBRATION CURVE
# ============================================================

bins = np.linspace(0, 1, 7)

d["calibration_bin"] = pd.cut(
    d["prob_mean"],
    bins=bins,
    include_lowest=True,
)

cal = (
    d.groupby(
        "calibration_bin",
        observed=True,
    )
    .agg(
        mean_pred=("prob_mean", "mean"),
        actual_rate=("true_label", "mean"),
        count=("true_label", "size"),
    )
    .reset_index()
)

plt.figure(figsize=(7, 6))

plt.plot(
    cal["mean_pred"],
    cal["actual_rate"],
    marker="o",
    label="Hierarchical-HaGAT",
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect calibration",
)

plt.xlabel("Mean predicted score")
plt.ylabel("Observed positive rate")
plt.title("Hierarchical-HaGAT calibration")
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTDIR}/hierarchical_hagat_calibration.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y,
    pred,
)

fig, ax = plt.subplots(
    figsize=(6, 6),
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Negative",
        "Positive",
    ],
)

disp.plot(
    ax=ax,
)

ax.set_title(
    "Hierarchical-HaGAT confusion matrix"
)

fig.tight_layout()

fig.savefig(
    f"{OUTDIR}/hierarchical_hagat_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# SUMMARY
# ============================================================

print("Figures saved:")
print(
    f"{OUTDIR}/hierarchical_hagat_roc_curve.png"
)
print(
    f"{OUTDIR}/hierarchical_hagat_pr_curve.png"
)
print(
    f"{OUTDIR}/hierarchical_hagat_calibration.png"
)
print(
    f"{OUTDIR}/hierarchical_hagat_confusion_matrix.png"
)
print()
print(f"ROC-AUC: {roc_auc:.6f}")
print(f"Average Precision: {ap:.6f}")
