import glob
import os
import re
import pandas as pd


RESULTS = "results"
OUT = os.path.join(
    RESULTS,
    "canonical_5seed_model_metrics.csv",
)


rows = []


def add(model, seed, roc, pr, f1_05, f1_val):
    rows.append({
        "model": model,
        "seed": seed,
        "test_roc_auc": roc,
        "test_pr_auc": pr,
        "test_f1_0_5": f1_05,
        "test_f1_val": f1_val,
    })


# ============================================================
# GCN
# ============================================================

add("GCN", 42, 0.9333, 0.9207, 0.8678, 0.8638)

# Recovered from gcn_clean_final_metrics.csv.
# This row matches the known seed-52 metrics.
add("GCN", 52, 0.9333016801, 0.9203990988, 0.8697986577, 0.8657534247)

for seed in [62, 72, 82]:
    path = os.path.join(
        RESULTS,
        f"gcn_clean_seed_{seed}_metrics.csv",
    )

    df = pd.read_csv(path)
    r = df.iloc[0]

    add(
        "GCN",
        seed,
        float(r["test_roc_auc"]),
        float(r["test_pr_auc"]),
        float(r["test_f1_0_5"]),
        float(r["test_f1_val_threshold"]),
    )


# ============================================================
# GAT
# ============================================================

# Recovered from locked seed-42 run.
add("GAT", 42, 0.9384, 0.9195, 0.8506, 0.8877)

for seed in [52, 62, 72, 82]:
    path = os.path.join(
        RESULTS,
        f"gat_clean_seed_{seed}_metrics.csv",
    )

    df = pd.read_csv(path)
    r = df.iloc[0]

    add(
        "GAT",
        seed,
        float(r["test_roc_auc"]),
        float(r["test_pr_auc"]),
        float(r["test_f1_0_5"]),
        float(r["test_f1_val_threshold"]),
    )


# ============================================================
# HetGAT
# ============================================================

# Recovered from locked seed-42 run.
add("HetGAT", 42, 0.9342, 0.9210, 0.8776, 0.8821)

for seed in [52, 62, 72, 82]:
    path = os.path.join(
        RESULTS,
        f"hagat_clean_seed_{seed}_metrics.csv",
    )

    df = pd.read_csv(path)
    r = df.iloc[0]

    add(
        "HetGAT",
        seed,
        float(r["test_roc_auc"]),
        float(r["test_pr_auc"]),
        float(r["test_f1_0_5"]),
        float(r["test_f1_val_threshold"]),
    )


# ============================================================
# Full Hierarchical-HaGAT
# ============================================================

for seed in [42, 52, 62, 72, 82]:
    path = os.path.join(
        RESULTS,
        f"hierarchical_hagat_clean_seed_{seed}_metrics.csv",
    )

    df = pd.read_csv(path)
    r = df.iloc[0]

    add(
        "Hierarchical-HaGAT",
        seed,
        float(r["test_roc_auc"]),
        float(r["test_pr_auc"]),
        float(r["test_f1_0_5"]),
        float(r["test_f1_val_threshold"]),
    )


# ============================================================
# H-HaGAT - Relation Attention
# ============================================================

for seed in [42, 52, 62, 72, 82]:
    path = os.path.join(
        RESULTS,
        f"hierarchical_hagat_no_relation_attention_seed_{seed}_metrics.csv",
    )

    df = pd.read_csv(path)
    r = df.iloc[0]

    add(
        "H-HaGAT - Relation Attention",
        seed,
        float(r["test_roc_auc"]),
        float(r["test_pr_auc"]),
        float(r["test_f1_0.50"]),
        float(r["test_f1_val_threshold"]),
    )


# ============================================================
# H-HaGAT - Second Message Passing
# ============================================================

for seed in [42, 52, 62, 72, 82]:
    path = os.path.join(
        RESULTS,
        f"hierarchical_hagat_no_second_mp_seed_{seed}_metrics.csv",
    )

    df = pd.read_csv(path)
    r = df.iloc[0]

    add(
        "H-HaGAT - Second MP",
        seed,
        float(r["test_roc_auc"]),
        float(r["test_pr_auc"]),
        float(r["test_f1_0.50"]),
        float(r["test_f1_val_threshold"]),
    )


# ============================================================
# VALIDATION
# ============================================================

result = pd.DataFrame(rows)

expected_models = [
    "GCN",
    "GAT",
    "HetGAT",
    "Hierarchical-HaGAT",
    "H-HaGAT - Relation Attention",
    "H-HaGAT - Second MP",
]

expected_seeds = {42, 52, 62, 72, 82}

print("=" * 80)
print("CANONICAL MODEL/SEED COVERAGE")
print("=" * 80)

for model in expected_models:
    subset = result[result["model"] == model]
    seeds = set(subset["seed"].astype(int))

    print(
        f"{model:35s}: "
        f"{len(subset)}/5 | "
        f"{sorted(seeds)}"
    )

    if seeds != expected_seeds:
        raise RuntimeError(
            f"Incomplete seeds for {model}: {sorted(seeds)}"
        )

    if len(subset) != 5:
        raise RuntimeError(
            f"Expected exactly 5 rows for {model}"
        )


# Check duplicate model-seed combinations.
dupes = result[
    result.duplicated(
        subset=["model", "seed"],
        keep=False,
    )
]

if len(dupes) > 0:
    print("\nDUPLICATES FOUND:")
    print(dupes.to_string(index=False))
    raise RuntimeError(
        "Duplicate model/seed combinations detected."
    )


result = result.sort_values(
    ["model", "seed"]
).reset_index(drop=True)


result.to_csv(
    OUT,
    index=False,
)


print()
print(f"TOTAL ROWS: {len(result)}")
print(f"Saved: {OUT}")
print()
print(result.to_string(index=False))
