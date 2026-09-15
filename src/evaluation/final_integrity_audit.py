import os
import hashlib
import pandas as pd


ROOT = "."
TRAIN = "data/processed/train.csv"
VAL = "data/processed/val.csv"
TEST = "data/processed/test.csv"
SOURCE = "data/processed/interactions_clean.csv"
CANONICAL = "results/canonical_5seed_model_metrics.csv"


def pair_set(df):
    return set(
        zip(
            df["drug_id"].astype(int),
            df["microbe_id"].astype(int),
        )
    )


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_file(path):
    if not os.path.exists(path):
        print(f"[MISSING] {path}")
        return False
    print(f"[OK]      {path}")
    return True


print("=" * 110)
print("DRUGMICROBEAI REPRODUCIBILITY + INTEGRITY AUDIT")
print("=" * 110)


# ============================================================
# 1. Required files
# ============================================================

print("\n" + "-" * 110)
print("REQUIRED FILES")
print("-" * 110)

required = [
    TRAIN,
    VAL,
    TEST,
    SOURCE,
    CANONICAL,
]

all_present = all(
    check_file(p)
    for p in required
)

if not all_present:
    raise RuntimeError(
        "Required files are missing."
    )


# ============================================================
# 2. Load datasets
# ============================================================

train = pd.read_csv(TRAIN)
val = pd.read_csv(VAL)
test = pd.read_csv(TEST)
source = pd.read_csv(SOURCE)
canonical = pd.read_csv(CANONICAL)


# ============================================================
# 3. Basic dimensions
# ============================================================

print("\n" + "-" * 110)
print("DATASET DIMENSIONS")
print("-" * 110)

for name, df in [
    ("SOURCE", source),
    ("TRAIN", train),
    ("VAL", val),
    ("TEST", test),
]:
    print(
        f"{name:10s}: "
        f"{len(df):6d} rows"
    )


# ============================================================
# 4. Labels
# ============================================================

print("\n" + "-" * 110)
print("LABEL COUNTS")
print("-" * 110)

for name, df in [
    ("TRAIN", train),
    ("VAL", val),
    ("TEST", test),
]:
    print(
        f"{name:10s}: "
        f"positive={int((df['label'] == 1).sum()):4d}, "
        f"negative={int((df['label'] == 0).sum()):4d}"
    )


# ============================================================
# 5. Pair overlap
# ============================================================

train_pairs = pair_set(train)
val_pairs = pair_set(val)
test_pairs = pair_set(test)
source_pairs = pair_set(source)

print("\n" + "-" * 110)
print("PAIR OVERLAP AUDIT")
print("-" * 110)

overlaps = {
    "train_vs_val": train_pairs & val_pairs,
    "train_vs_test": train_pairs & test_pairs,
    "val_vs_test": val_pairs & test_pairs,
}

for name, overlap in overlaps.items():
    print(
        f"{name:18s}: {len(overlap)}"
    )
    if overlap:
        print("  EXAMPLES:", list(overlap)[:10])


# ============================================================
# 6. Source duplicates / conflicts
# ============================================================

print("\n" + "-" * 110)
print("SOURCE DATASET AUDIT")
print("-" * 110)

source_duplicate_rows = int(
    source.duplicated(
        subset=["drug_id", "microbe_id"],
        keep=False,
    ).sum()
)

source_unique_pairs = len(
    source.drop_duplicates(
        subset=["drug_id", "microbe_id"]
    )
)

print(
    "Source rows:",
    len(source)
)

print(
    "Unique source pairs:",
    source_unique_pairs
)

print(
    "Duplicate pair rows:",
    source_duplicate_rows
)

conflicting = (
    source.groupby(
        ["drug_id", "microbe_id"]
    )["label"]
    .nunique()
)

conflicting_pairs = int(
    (conflicting > 1).sum()
)

print(
    "Conflicting label pairs:",
    conflicting_pairs
)


# ============================================================
# 7. Negative leakage audit
# ============================================================

known_positive_pairs = pair_set(
    source[source["label"] == 1]
)

print("\n" + "-" * 110)
print("PSEUDO-NEGATIVE LEAKAGE AUDIT")
print("-" * 110)

for name, df in [
    ("TRAIN", train),
    ("VAL", val),
    ("TEST", test),
]:
    negative_pairs = pair_set(
        df[df["label"] == 0]
    )

    leakage = (
        negative_pairs
        & known_positive_pairs
    )

    print(
        f"{name:10s}: "
        f"{len(leakage)} negative pairs "
        f"overlap known positives"
    )

    if leakage:
        print(
            "  EXAMPLES:",
            list(leakage)[:10]
        )


# ============================================================
# 8. Positive holdout audit
# ============================================================

print("\n" + "-" * 110)
print("POSITIVE HOLDOUT AUDIT")
print("-" * 110)

train_positive_pairs = pair_set(
    train[train["label"] == 1]
)

for name, df in [
    ("VAL", val),
    ("TEST", test),
]:
    positive_pairs = pair_set(
        df[df["label"] == 1]
    )

    leaked = (
        positive_pairs
        & train_positive_pairs
    )

    print(
        f"{name:10s}: "
        f"{len(leaked)} positive pairs "
        f"already present in train"
    )

    if leaked:
        print(
            "  EXAMPLES:",
            list(leaked)[:10]
        )


# ============================================================
# 9. Node coverage
# ============================================================

print("\n" + "-" * 110)
print("NODE COVERAGE")
print("-" * 110)

for name, df in [
    ("TRAIN", train),
    ("VAL", val),
    ("TEST", test),
]:
    print(
        f"{name:10s}: "
        f"drugs={df['drug_id'].nunique():4d}, "
        f"microbes={df['microbe_id'].nunique():3d}"
    )

print(
    "\nExpected total nodes: "
    "1379 drugs + 175 microbes"
)


# ============================================================
# 10. Canonical metrics coverage
# ============================================================

print("\n" + "-" * 110)
print("CANONICAL RESULTS AUDIT")
print("-" * 110)

expected_models = [
    "GCN",
    "GAT",
    "HetGAT",
    "Hierarchical-HaGAT",
    "H-HaGAT - Relation Attention",
    "H-HaGAT - Second MP",
]

expected_seeds = {
    42,
    52,
    62,
    72,
    82,
}

print(
    "Canonical rows:",
    len(canonical)
)

for model in expected_models:
    subset = canonical[
        canonical["model"] == model
    ]

    seeds = set(
        subset["seed"].astype(int)
    )

    print(
        f"{model:40s}: "
        f"{len(subset)}/5, "
        f"seeds={sorted(seeds)}"
    )

    if seeds != expected_seeds:
        raise RuntimeError(
            f"Canonical seed mismatch for {model}"
        )


# ============================================================
# 11. Check metric columns
# ============================================================

required_metric_columns = [
    "model",
    "seed",
    "test_roc_auc",
    "test_pr_auc",
    "test_f1_0_5",
    "test_f1_val",
]

print("\nMetric columns:")
for col in required_metric_columns:
    status = (
        "OK"
        if col in canonical.columns
        else "MISSING"
    )
    print(
        f"  {col:22s}: {status}"
    )

if not all(
    col in canonical.columns
    for col in required_metric_columns
):
    raise RuntimeError(
        "Canonical metric columns incomplete."
    )


# ============================================================
# 12. Check H-HaGAT checkpoints
# ============================================================

print("\n" + "-" * 110)
print("H-HaGAT CHECKPOINT AUDIT")
print("-" * 110)

checkpoint_dir = "saved_models"

for seed in [42, 52, 62, 72, 82]:
    path = os.path.join(
        checkpoint_dir,
        f"best_hierarchical_hagat_clean_seed_{seed}_model.pth",
    )

    check_file(path)


# ============================================================
# 13. SHA256 hashes
# ============================================================

print("\n" + "-" * 110)
print("DATASET SHA256 HASHES")
print("-" * 110)

hash_rows = []

for path in [
    SOURCE,
    TRAIN,
    VAL,
    TEST,
]:
    digest = sha256(path)

    hash_rows.append({
        "file": path,
        "sha256": digest,
    })

    print(
        f"{path:45s} {digest}"
    )

pd.DataFrame(hash_rows).to_csv(
    "results/reproducibility_file_hashes.csv",
    index=False,
)


# ============================================================
# 14. FINAL PASS/FAIL
# ============================================================

print("\n" + "=" * 110)
print("FINAL AUDIT STATUS")
print("=" * 110)

failures = []

for name, overlap in overlaps.items():
    if overlap:
        failures.append(
            f"Pair overlap: {name}"
        )

if source_duplicate_rows:
    failures.append(
        "Source duplicate pairs detected"
    )

if conflicting_pairs:
    failures.append(
        "Source conflicting labels detected"
    )

for name, df in [
    ("TRAIN", train),
    ("VAL", val),
    ("TEST", test),
]:
    negative_pairs = pair_set(
        df[df["label"] == 0]
    )

    if negative_pairs & known_positive_pairs:
        failures.append(
            f"Negative leakage in {name}"
        )

for name, df in [
    ("VAL", val),
    ("TEST", test),
]:
    positive_pairs = pair_set(
        df[df["label"] == 1]
    )

    if positive_pairs & train_positive_pairs:
        failures.append(
            f"Positive holdout leakage in {name}"
        )

if failures:
    print("\nFAILURES:")
    for failure in failures:
        print(" -", failure)

    raise RuntimeError(
        f"Integrity audit FAILED: {len(failures)} issue(s)"
    )

print("\nALL CHECKS PASSED.")
print(
    "Reproducibility hash file:",
    "results/reproducibility_file_hashes.csv"
)
