from pathlib import Path
import pandas as pd
import networkx as nx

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

def positive_pairs(df):
    return pairs(df[df.label == 1])

def degree_targets(df):
    p = df[df.label == 1]

    dd = p.groupby("drug_id").size().astype(int).to_dict()
    md = p.groupby("microbe_id").size().astype(int).to_dict()

    return dd, md

def max_feasible(positive_df, forbidden):
    dd, md = degree_targets(positive_df)

    source = "__S__"
    sink = "__T__"

    G = nx.DiGraph()

    for d, cap in dd.items():
        G.add_edge(source, ("D", int(d)), capacity=int(cap))

    for m, cap in md.items():
        G.add_edge(("M", int(m)), sink, capacity=int(cap))

    for d in dd:
        for m in md:
            if (int(d), int(m)) not in forbidden:
                G.add_edge(
                    ("D", int(d)),
                    ("M", int(m)),
                    capacity=1
                )

    value, _ = nx.maximum_flow(G, source, sink)
    return value, sum(dd.values())

print("=" * 70)
print("SEARCHING FOR FEASIBLE VAL/TEST POSITIVE SPLIT")
print("=" * 70)

val_pos = VAL[VAL.label == 1].copy()
test_pos = TEST[TEST.label == 1].copy()

all_eval_pos = pd.concat(
    [val_pos, test_pos],
    ignore_index=True
)

print("Evaluation positives:", len(all_eval_pos))
print("Original VAL:", len(val_pos))
print("Original TEST:", len(test_pos))

# We only exchange positive pairs between VAL and TEST.
# TRAIN remains untouched.
#
# Search progressively farther from the original 371/370 split.

for shift in range(0, 51):

    candidates = []

    if shift == 0:
        candidates = [(371, 370)]
    else:
        candidates = [
            (371 + shift, 370 - shift),
            (371 - shift, 370 + shift),
        ]

    for val_n, test_n in candidates:

        if val_n <= 0 or test_n <= 0:
            continue

        if val_n + test_n != len(all_eval_pos):
            continue

        # Deterministic candidate ordering.
        candidate = all_eval_pos.sample(
            frac=1,
            random_state=42
        ).reset_index(drop=True)

        candidate_val = candidate.iloc[:val_n].copy()
        candidate_test = candidate.iloc[val_n:].copy()

        val_forbidden = (
            ALL_POS |
            TRAIN_NEG |
            pairs(candidate_val)
        )

        test_forbidden = (
            ALL_POS |
            TRAIN_NEG |
            pairs(candidate_val) |
            pairs(candidate_test)
        )

        vf, vr = max_feasible(
            candidate_val,
            val_forbidden
        )

        tf, tr = max_feasible(
            candidate_test,
            test_forbidden
        )

        print(
            f"VAL={val_n:3d} TEST={test_n:3d} | "
            f"VAL feasible={vf}/{vr} | "
            f"TEST feasible={tf}/{tr}"
        )

        if vf == vr and tf == tr:
            print()
            print("=" * 70)
            print("FEASIBLE SPLIT FOUND")
            print("=" * 70)
            print("VAL positives :", val_n)
            print("TEST positives:", test_n)
            print("VAL matching  :", vf)
            print("TEST matching :", tf)
            print()
            print("IMPORTANT:")
            print("This script ONLY searches feasibility.")
            print("It does not overwrite your datasets.")
            print("=" * 70)

            raise SystemExit(0)

print()
print("No feasible split found within ±50.")
