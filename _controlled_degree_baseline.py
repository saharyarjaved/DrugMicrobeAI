import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score

P = Path("data/processed")

train = pd.read_csv(P / "degree_preserving/train_controlled.csv")
val = pd.read_csv(P / "degree_preserving/val.csv")
test = pd.read_csv(P / "degree_preserving/test.csv")

# Positive training graph degrees only
pos = train[train["label"] == 1]

drug_deg = pos.groupby("drug_id").size()
microbe_deg = pos.groupby("microbe_id").size()

def score(df):
    d = np.log1p(
        drug_deg.reindex(df["drug_id"]).fillna(0).to_numpy()
    )
    m = np.log1p(
        microbe_deg.reindex(df["microbe_id"]).fillna(0).to_numpy()
    )
    return d + m

print("=" * 70)
print("CONTROLLED DEGREE-ONLY BASELINE")
print("=" * 70)

for name, df in [
    ("VAL", val),
    ("TEST", test),
]:
    y = df["label"].to_numpy()
    z = score(df)

    print()
    print(name)
    print("ROC-AUC :", roc_auc_score(y, z))
    print("PR-AUC  :", average_precision_score(y, z))

print()
print("=" * 70)
print("DONE")
print("=" * 70)
