from pathlib import Path
import pandas as pd
import numpy as np

RESULTS = Path("results")

models = {
    "GCN": "gcn",
    "GAT": "gat",
    "HaGAT": "hagat",
}

# Seed 42 was recorded before seed-specific output naming.
seed42 = {
    "GCN":   {"ROC-AUC": 0.9333, "PR-AUC": 0.9207, "F1@0.50": 0.8678, "F1@Val": 0.8638},
    "GAT":   {"ROC-AUC": 0.9384, "PR-AUC": 0.9195, "F1@0.50": 0.8506, "F1@Val": 0.8877},
    "HaGAT": {"ROC-AUC": 0.9342, "PR-AUC": 0.9210, "F1@0.50": 0.8776, "F1@Val": 0.8821},
}

# GCN seed 52 was successfully run before seed-specific filename fix.
seed52_gcn = {
    "ROC-AUC": 0.9333,
    "PR-AUC": 0.9204,
    "F1@0.50": 0.8698,
    "F1@Val": 0.8658,
}

rows = []

for model, prefix in models.items():
    for seed in [42, 52, 62, 72, 82]:

        # Historical seed 42
        if seed == 42:
            rows.append({
                "Model": model,
                "Seed": seed,
                **seed42[model],
            })
            continue

        # Historical GCN seed 52
        if model == "GCN" and seed == 52:
            rows.append({
                "Model": model,
                "Seed": seed,
                **seed52_gcn,
            })
            continue

        path = RESULTS / f"{prefix}_clean_seed_{seed}_metrics.csv"

        if not path.exists():
            print(f"ERROR: Missing file: {path}")
            continue

        df = pd.read_csv(path)

        if len(df) != 1:
            print(f"ERROR: Expected 1 row in {path}, found {len(df)}")
            continue

        r = df.iloc[0]

        rows.append({
            "Model": model,
            "Seed": seed,
            "ROC-AUC": float(r["test_roc_auc"]),
            "PR-AUC": float(r["test_pr_auc"]),
            "F1@0.50": float(r["test_f1_0_5"]),
            "F1@Val": float(r["test_f1_val_threshold"]),
        })

raw = pd.DataFrame(rows)

print("\n" + "=" * 110)
print("5-SEED RAW RESULTS")
print("=" * 110)
print(raw.to_string(index=False))

summary_rows = []

for model in models:
    sub = raw[raw["Model"] == model]

    summary_rows.append({
        "Model": model,
        "Seeds": len(sub),
        "ROC-AUC Mean": sub["ROC-AUC"].mean(),
        "ROC-AUC Std": sub["ROC-AUC"].std(ddof=1),
        "PR-AUC Mean": sub["PR-AUC"].mean(),
        "PR-AUC Std": sub["PR-AUC"].std(ddof=1),
        "F1@0.50 Mean": sub["F1@0.50"].mean(),
        "F1@0.50 Std": sub["F1@0.50"].std(ddof=1),
        "F1@Val Mean": sub["F1@Val"].mean(),
        "F1@Val Std": sub["F1@Val"].std(ddof=1),
    })

summary = pd.DataFrame(summary_rows)

print("\n" + "=" * 110)
print("5-SEED SUMMARY — MEAN ± STD")
print("=" * 110)

for _, r in summary.iterrows():
    print(f"\n{r['Model']}  (n={int(r['Seeds'])})")
    print(f"ROC-AUC : {r['ROC-AUC Mean']:.4f} ± {r['ROC-AUC Std']:.4f}")
    print(f"PR-AUC  : {r['PR-AUC Mean']:.4f} ± {r['PR-AUC Std']:.4f}")
    print(f"F1@0.50 : {r['F1@0.50 Mean']:.4f} ± {r['F1@0.50 Std']:.4f}")
    print(f"F1@Val  : {r['F1@Val Mean']:.4f} ± {r['F1@Val Std']:.4f}")

raw.to_csv(RESULTS / "multiseed_raw_results.csv", index=False)
summary.to_csv(RESULTS / "multiseed_summary.csv", index=False)

print("\nSaved:")
print("results/multiseed_raw_results.csv")
print("results/multiseed_summary.csv")
