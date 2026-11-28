from pathlib import Path
import pandas as pd
import networkx as nx
import random

ROOT = Path("G:/Projects/DrugMicrobeAI")
P = ROOT / "data/processed"
OUT = P / "degree_preserving"
OUT.mkdir(parents=True, exist_ok=True)

SOURCE = pd.read_csv(P / "interactions_clean.csv")
TRAIN = pd.read_csv(P / "train.csv")
VAL = pd.read_csv(P / "val.csv")
TEST = pd.read_csv(P / "test.csv")

ALL_POS = set(zip(
    SOURCE.drug_id.astype(int),
    SOURCE.microbe_id.astype(int)
))

TRAIN_NEG = set(zip(
    TRAIN.loc[TRAIN.label == 0, "drug_id"].astype(int),
    TRAIN.loc[TRAIN.label == 0, "microbe_id"].astype(int)
))

def pairs(df):
    return set(zip(
        df.drug_id.astype(int),
        df.microbe_id.astype(int)
    ))

def degree_targets(df):
    p = df[df.label == 1]

    dd = p.groupby("drug_id").size().astype(int).to_dict()
    md = p.groupby("microbe_id").size().astype(int).to_dict()

    return dd, md

def exact_matching(positive_df, forbidden, seed):
    dd, md = degree_targets(positive_df)

    drugs = list(dd)
    microbes = list(md)

    rng = random.Random(seed)
    rng.shuffle(drugs)
    rng.shuffle(microbes)

    S = "__SOURCE__"
    T = "__SINK__"

    G = nx.DiGraph()

    for d in drugs:
        G.add_edge(
            S,
            ("D", int(d)),
            capacity=int(dd[d])
        )

    for m in microbes:
        G.add_edge(
            ("M", int(m)),
            T,
            capacity=int(md[m])
        )

    for d in drugs:
        for m in microbes:
            if (int(d), int(m)) in forbidden:
                continue

            G.add_edge(
                ("D", int(d)),
                ("M", int(m)),
                capacity=1
            )

    value, flow = nx.maximum_flow(G, S, T)

    required = sum(dd.values())

    if value != required:
        raise RuntimeError(
            f"Matching failed: {value}/{required}"
        )

    result = set()

    for d in drugs:
        for m in microbes:
            if flow[("D", int(d))].get(
                ("M", int(m)), 0
            ) == 1:
                result.add((int(d), int(m)))

    return result

# ============================================================
# POSITIVE PAIRS
# ============================================================

val_pos = VAL[VAL.label == 1].copy()
test_pos = TEST[TEST.label == 1].copy()

val_pos_pairs = pairs(val_pos)
test_pos_pairs = pairs(test_pos)

assert len(val_pos_pairs) == 371
assert len(test_pos_pairs) == 370
assert not (val_pos_pairs & test_pos_pairs)

# ============================================================
# VALIDATION NEGATIVES
# ============================================================

val_forbidden = (
    ALL_POS |
    TRAIN_NEG |
    val_pos_pairs |
    test_pos_pairs
)

val_neg = exact_matching(
    val_pos,
    val_forbidden,
    seed=1
)

assert len(val_neg) == 371
assert not (val_neg & ALL_POS)
assert not (val_neg & TRAIN_NEG)
assert not (val_neg & val_pos_pairs)
assert not (val_neg & test_pos_pairs)

# ============================================================
# TEST NEGATIVES
# ============================================================

test_forbidden = (
    ALL_POS |
    TRAIN_NEG |
    val_pos_pairs |
    test_pos_pairs |
    val_neg
)

test_neg = exact_matching(
    test_pos,
    test_forbidden,
    seed=10001
)

assert len(test_neg) == 370
assert not (test_neg & ALL_POS)
assert not (test_neg & TRAIN_NEG)
assert not (test_neg & val_pos_pairs)
assert not (test_neg & test_pos_pairs)
assert not (test_neg & val_neg)

# ============================================================
# NAMES
# ============================================================

drug_names = {}
microbe_names = {}

for df in [SOURCE, TRAIN, VAL, TEST]:
    for _, r in df.iterrows():
        d = int(r.drug_id)
        m = int(r.microbe_id)

        if pd.notna(r.get("drug_name")):
            drug_names[d] = r.drug_name

        if pd.notna(r.get("microbe_name")):
            microbe_names[m] = r.microbe_name

def negative_df(negatives):
    rows = []

    for d, m in sorted(negatives):
        rows.append({
            "drug_id": d,
            "drug_name": drug_names.get(d, ""),
            "microbe_id": m,
            "microbe_name": microbe_names.get(m, ""),
            "label": 0
        })

    return pd.DataFrame(rows)

# ============================================================
# BUILD FINAL VAL
# ============================================================

val_positive_out = val_pos[
    [
        "drug_id",
        "drug_name",
        "microbe_id",
        "microbe_name",
        "label"
    ]
].copy()

val_out = pd.concat(
    [
        val_positive_out,
        negative_df(val_neg)
    ],
    ignore_index=True
)

val_out = val_out.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# ============================================================
# BUILD FINAL TEST
# ============================================================

test_positive_out = test_pos[
    [
        "drug_id",
        "drug_name",
        "microbe_id",
        "microbe_name",
        "label"
    ]
].copy()

test_out = pd.concat(
    [
        test_positive_out,
        negative_df(test_neg)
    ],
    ignore_index=True
)

test_out = test_out.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# ============================================================
# WRITE
# ============================================================

val_out.to_csv(
    OUT / "val.csv",
    index=False
)

test_out.to_csv(
    OUT / "test.csv",
    index=False
)

# ============================================================
# FINAL AUDIT
# ============================================================

train_pairs = pairs(TRAIN)
val_pairs = pairs(val_out)
test_pairs = pairs(test_out)

print("=" * 70)
print("FINAL DEGREE-PRESERVING DATASET AUDIT")
print("=" * 70)

print()
print("Rows:")
print("TRAIN :", len(TRAIN))
print("VAL   :", len(val_out))
print("TEST  :", len(test_out))

print()
print("Labels:")
print("VAL  :", val_out.label.value_counts().sort_index().to_dict())
print("TEST :", test_out.label.value_counts().sort_index().to_dict())

print()
print("Unique pairs:")
print("VAL  :", len(val_pairs))
print("TEST :", len(test_pairs))

print()
print("Split overlap:")
print("TRAIN ∩ VAL  :", len(train_pairs & val_pairs))
print("TRAIN ∩ TEST :", len(train_pairs & test_pairs))
print("VAL ∩ TEST   :", len(val_pairs & test_pairs))

print()
print("Negative overlap:")
print("TRAIN NEG ∩ VAL NEG :",
      len(TRAIN_NEG & val_neg))
print("TRAIN NEG ∩ TEST NEG:",
      len(TRAIN_NEG & test_neg))
print("VAL NEG ∩ TEST NEG  :",
      len(val_neg & test_neg))

print()
print("Known-positive leakage:")
print("VAL NEG ∩ ALL POS :",
      len(val_neg & ALL_POS))
print("TEST NEG ∩ ALL POS:",
      len(test_neg & ALL_POS))

# Degree verification
def verify_degrees(positive_df, negative_pairs, name):
    dd, md = degree_targets(positive_df)

    drug_counts = {}
    microbe_counts = {}

    for d, m in negative_pairs:
        drug_counts[d] = drug_counts.get(d, 0) + 1
        microbe_counts[m] = microbe_counts.get(m, 0) + 1

    assert len(negative_pairs) == sum(dd.values())

    for d, target in dd.items():
        assert drug_counts.get(d, 0) == target

    for m, target in md.items():
        assert microbe_counts.get(m, 0) == target

    print(
        f"{name} degree preservation : PASS"
    )

verify_degrees(
    val_pos,
    val_neg,
    "VAL"
)

verify_degrees(
    test_pos,
    test_neg,
    "TEST"
)

assert len(val_out) == 742
assert len(test_out) == 740

assert val_out.label.value_counts()[1] == 371
assert val_out.label.value_counts()[0] == 371

assert test_out.label.value_counts()[1] == 370
assert test_out.label.value_counts()[0] == 370

assert len(train_pairs & val_pairs) == 0
assert len(train_pairs & test_pairs) == 0
assert len(val_pairs & test_pairs) == 0

assert len(TRAIN_NEG & val_neg) == 0
assert len(TRAIN_NEG & test_neg) == 0
assert len(val_neg & test_neg) == 0

assert len(val_neg & ALL_POS) == 0
assert len(test_neg & ALL_POS) == 0

print()
print("=" * 70)
print("AUDIT STATUS: PASS")
print("=" * 70)

print()
print("Created:")
print(OUT / "val.csv")
print(OUT / "test.csv")
