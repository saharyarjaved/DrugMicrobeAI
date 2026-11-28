from pathlib import Path
import pandas as pd
import networkx as nx
import random

ROOT = Path("G:/Projects/DrugMicrobeAI")
P = ROOT / "data/processed"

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
    return set(zip(df.drug_id.astype(int), df.microbe_id.astype(int)))

def degrees(df):
    p = df[df.label == 1]

    dd = p.groupby("drug_id").size().astype(int).to_dict()
    md = p.groupby("microbe_id").size().astype(int).to_dict()

    return dd, md

def exact_matching(positive_df, forbidden, seed):
    dd, md = degrees(positive_df)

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
            pair = (int(d), int(m))

            if pair in forbidden:
                continue

            G.add_edge(
                ("D", int(d)),
                ("M", int(m)),
                capacity=1
            )

    value, flow = nx.maximum_flow(G, S, T)

    required = sum(dd.values())

    if value != required:
        return None, value, required

    result = set()

    for d in drugs:
        for m in microbes:
            if flow[("D", int(d))].get(("M", int(m)), 0) == 1:
                result.add((int(d), int(m)))

    return result, value, required


val_pos = VAL[VAL.label == 1]
test_pos = TEST[TEST.label == 1]

test_pos_pairs = pairs(test_pos)

base_val_forbidden = ALL_POS | TRAIN_NEG | pairs(val_pos)

base_test_forbidden = (
    ALL_POS |
    TRAIN_NEG |
    pairs(val_pos) |
    test_pos_pairs
)

print("=" * 70)
print("JOINT VAL/TEST NEGATIVE FEASIBILITY SEARCH")
print("=" * 70)

print("VAL negatives required :", len(val_pos))
print("TEST negatives required:", len(test_pos))

for seed in range(1, 501):

    val_neg, vf, vr = exact_matching(
        val_pos,
        base_val_forbidden,
        seed
    )

    if val_neg is None:
        continue

    test_forbidden = base_test_forbidden | val_neg

    test_neg, tf, tr = exact_matching(
        test_pos,
        test_forbidden,
        seed + 10000
    )

    if test_neg is not None:

        print()
        print("=" * 70)
        print("JOINT FEASIBILITY FOUND")
        print("=" * 70)
        print("Seed       :", seed)
        print("VAL        :", vf, "/", vr)
        print("TEST       :", tf, "/", tr)
        print("VAL neg    :", len(val_neg))
        print("TEST neg   :", len(test_neg))
        print("Cross-over :", len(val_neg & test_neg))
        print("=" * 70)

        assert len(val_neg) == len(val_pos)
        assert len(test_neg) == len(test_pos)

        assert not (val_neg & ALL_POS)
        assert not (test_neg & ALL_POS)

        assert not (val_neg & TRAIN_NEG)
        assert not (test_neg & TRAIN_NEG)

        assert not (val_neg & test_pos_pairs)
        assert not (test_neg & pairs(val_pos))

        assert not (val_neg & test_neg)

        print("AUDIT: PASS")

        raise SystemExit(0)

print()
print("NO JOINTLY FEASIBLE MATCHING FOUND IN 500 SEEDS")
