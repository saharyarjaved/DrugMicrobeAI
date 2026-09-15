from pathlib import Path
import pandas as pd
from scipy.stats import ttest_rel

results = pd.read_csv("results/multiseed_raw_results.csv")

metrics = ["ROC-AUC", "PR-AUC", "F1@0.50", "F1@Val"]
pairs = [
    ("GAT", "GCN"),
    ("HaGAT", "GCN"),
    ("GAT", "HaGAT"),
]

rows = []

for metric in metrics:
    for a, b in pairs:
        xa = results[results["Model"] == a].set_index("Seed")[metric].sort_index()
        xb = results[results["Model"] == b].set_index("Seed")[metric].sort_index()

        d = xa - xb
        t_stat, p_value = ttest_rel(xa, xb)

        rows.append({
            "Metric": metric,
            "Model_A": a,
            "Model_B": b,
            "A_Mean": xa.mean(),
            "B_Mean": xb.mean(),
            "Mean_Difference_A_minus_B": d.mean(),
            "Std_Difference": d.std(ddof=1),
            "t_statistic": t_stat,
            "p_value": p_value,
        })

out = pd.DataFrame(rows)
out.to_csv("results/statistical_comparison.csv", index=False)

print("\n" + "=" * 110)
print("PAIRED SEED-WISE STATISTICAL COMPARISON")
print("=" * 110)
print(out.to_string(index=False))
print("\nSaved: results/statistical_comparison.csv")
