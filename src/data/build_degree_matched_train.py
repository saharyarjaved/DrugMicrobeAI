import pandas as pd
import numpy as np

INPUT = "data/processed/train.csv"
OUTPUT = "data/processed/degree_matched/train.csv"

CALIPER = 0.50
SEED = 42

df = pd.read_csv(INPUT)

pos = df[df["label"] == 1].copy()

# Degrees ONLY from positive training graph
drug_degree = pos.groupby("drug_id").size()
microbe_degree = pos.groupby("microbe_id").size()

pos["drug_degree"] = pos["drug_id"].map(drug_degree)
pos["microbe_degree"] = pos["microbe_id"].map(microbe_degree)

# All possible unknown pairs
drugs = sorted(pos["drug_id"].unique())
microbes = sorted(pos["microbe_id"].unique())

known_positive = set(zip(pos["drug_id"], pos["microbe_id"]))

candidate_pairs = []

for d in drugs:
    for m in microbes:
        if (d, m) not in known_positive:
            candidate_pairs.append(
                (d, m, int(drug_degree[d]), int(microbe_degree[m]))
            )

cand = pd.DataFrame(
    candidate_pairs,
    columns=[
        "drug_id",
        "microbe_id",
        "drug_degree",
        "microbe_degree",
    ],
)

print("Degree-matched negative generation")
print("----------------------------------")
print("Positive pairs:", len(pos))
print("Candidate negatives:", len(cand))
print("Caliper:", CALIPER)

# Log-degree coordinates
cand_dd = np.log1p(
    cand["drug_degree"].to_numpy(dtype=np.float32)
)
cand_md = np.log1p(
    cand["microbe_degree"].to_numpy(dtype=np.float32)
)

# Process positives individually.
# No giant distance matrix is created.
rng = np.random.default_rng(SEED)

# Hard-to-match positives first.
# Number of candidates inside the caliper is calculated one positive
# at a time.
candidate_counts = []

for _, row in pos.iterrows():
    dd = np.log1p(float(row["drug_degree"]))
    md = np.log1p(float(row["microbe_degree"]))

    dist = np.sqrt(
        (cand_dd - dd) ** 2 +
        (cand_md - md) ** 2
    )

    candidate_counts.append(int(np.sum(dist <= CALIPER)))

pos = pos.copy()
pos["_candidate_count"] = candidate_counts

pos = pos.sort_values(
    ["_candidate_count", "drug_id", "microbe_id"]
).reset_index(drop=True)

used = set()
matched = []

for _, row in pos.iterrows():

    dd = np.log1p(float(row["drug_degree"]))
    md = np.log1p(float(row["microbe_degree"]))

    dist = np.sqrt(
        (cand_dd - dd) ** 2 +
        (cand_md - md) ** 2
    )

    valid = np.where(dist <= CALIPER)[0]

    # Remove already-used negative pairs
    available = [
        j for j in valid
        if j not in used
    ]

    if not available:
        continue

    available_dist = dist[available]
    min_dist = float(available_dist.min())

    best = [
        j for j, d in zip(available, available_dist)
        if np.isclose(d, min_dist)
    ]

    j = int(rng.choice(best))

    used.add(j)

    matched.append({
        "positive_drug_id": int(row["drug_id"]),
        "positive_microbe_id": int(row["microbe_id"]),
        "negative_drug_id": int(cand.iloc[j]["drug_id"]),
        "negative_microbe_id": int(cand.iloc[j]["microbe_id"]),
        "distance": min_dist,
    })

matched_df = pd.DataFrame(matched)

print("\nMatching result")
print("---------------")
print("Matched:", len(matched_df))
print("Unmatched:", len(pos) - len(matched_df))
print("Coverage:", round(len(matched_df) / len(pos), 4))

if len(matched_df):
    print("\nDistance summary:")
    print(
        matched_df["distance"].describe(
            percentiles=[0.5, 0.75, 0.90, 0.95, 0.99]
        )
    )

# Build benchmark
positive_out = pos[
    ["drug_id", "microbe_id"]
].copy()

positive_out["label"] = 1

negative_out = matched_df[
    ["negative_drug_id", "negative_microbe_id"]
].rename(
    columns={
        "negative_drug_id": "drug_id",
        "negative_microbe_id": "microbe_id",
    }
)

negative_out["label"] = 0

benchmark = pd.concat(
    [positive_out, negative_out],
    ignore_index=True
)

benchmark = benchmark.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

# Integrity checks
assert benchmark.duplicated(
    ["drug_id", "microbe_id"]
).sum() == 0

benchmark_pairs = set(
    zip(
        benchmark["drug_id"],
        benchmark["microbe_id"]
    )
)

assert len(
    benchmark_pairs & known_positive
) == len(
    positive_out
)

# Actually verify negatives are not known positives
negative_pairs = set(
    zip(
        negative_out["drug_id"],
        negative_out["microbe_id"]
    )
)

assert len(
    negative_pairs & known_positive
) == 0

assert len(negative_pairs) == len(negative_out)

benchmark.to_csv(
    OUTPUT,
    index=False
)

print("\nSaved:", OUTPUT)
print("Rows:", len(benchmark))
print(
    "Positive:",
    int((benchmark["label"] == 1).sum())
)
print(
    "Negative:",
    int((benchmark["label"] == 0).sum())
)
print("Duplicate pairs: 0")
print("Known-positive leakage: 0")
