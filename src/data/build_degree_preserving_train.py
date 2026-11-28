import pandas as pd
import networkx as nx
import random
from pathlib import Path

INPUT = "data/processed/train.csv"
OUTPUT = "data/processed/degree_preserving/train.csv"

SEED = 42
MAX_RESTARTS = 50
MAX_SWITCH_ATTEMPTS = 200000

random.seed(SEED)

df = pd.read_csv(INPUT)

pos = df[df["label"] == 1].copy()

# Positive training graph
drug_degree = pos.groupby("drug_id").size().to_dict()
microbe_degree = pos.groupby("microbe_id").size().to_dict()

drugs = sorted(drug_degree)
microbes = sorted(microbe_degree)

known_positive = set(
    zip(pos["drug_id"], pos["microbe_id"])
)

required_edges = len(pos)

print("=== EXACT DEGREE-PRESERVING NEGATIVE GENERATOR ===")
print("Positive edges:", required_edges)
print("Drugs:", len(drugs))
print("Microbes:", len(microbes))
print("Known positive pairs:", len(known_positive))
print("Target drug degree sum:", sum(drug_degree.values()))
print("Target microbe degree sum:", sum(microbe_degree.values()))

assert sum(drug_degree.values()) == required_edges
assert sum(microbe_degree.values()) == required_edges


def build_initial_graph():
    drugs = sorted(drug_degree.keys())
    microbes = sorted(microbe_degree.keys())

    drug_seq = [drug_degree[d] for d in drugs]
    microbe_seq = [microbe_degree[m] for m in microbes]

    G = nx.bipartite.havel_hakimi_graph(
        drug_seq,
        microbe_seq
    )

    old_drug_nodes = list(range(len(drugs)))
    old_microbe_nodes = list(
        range(len(drugs), len(drugs) + len(microbes))
    )

    mapping = {}

    for old, d in zip(old_drug_nodes, drugs):
        mapping[old] = f"D_{d}"

    for old, m in zip(old_microbe_nodes, microbes):
        mapping[old] = f"M_{m}"

    G = nx.relabel_nodes(G, mapping)

    for d in drugs:
        assert G.degree[f"D_{d}"] == drug_degree[d], (
            f"Drug degree mismatch for {d}: "
            f"{G.degree[f'D_{d}']} != {drug_degree[d]}"
        )

    for m in microbes:
        assert G.degree[f"M_{m}"] == microbe_degree[m], (
            f"Microbe degree mismatch for {m}: "
            f"{G.degree[f'M_{m}']} != {microbe_degree[m]}"
        )

    print("Initial Havel-Hakimi graph degree check: PASS")

    return G

def convert_pair(u, v):
    if str(u).startswith("D_"):
        d = int(str(u)[2:])
        m = int(str(v)[2:])
    else:
        d = int(str(v)[2:])
        m = int(str(u)[2:])

    return d, m


def forbidden_edges(G):
    bad = []

    for u, v in G.edges():
        pair = convert_pair(u, v)

        if pair in known_positive:
            bad.append((u, v))

    return bad


def degree_preserving_switch(G, bad_edge):
    """
    Try to remove one forbidden edge using a 2-switch:

        (D1,M1) + (D2,M2)
                 ↓
        (D1,M2) + (D2,M1)

    Degree of every node remains unchanged.
    """

    u1, v1 = bad_edge

    # Identify the drug/microbe orientation.
    if str(u1).startswith("D_"):
        d1, m1 = u1, v1
    else:
        d1, m1 = v1, u1

    drugs_available = [
        n for n in G.nodes()
        if str(n).startswith("D_")
        and n != d1
    ]

    random.shuffle(drugs_available)

    for d2 in drugs_available:

        # Need an existing edge from d2 to some microbe m2.
        neighbors = list(G.neighbors(d2))
        random.shuffle(neighbors)

        for m2 in neighbors:

            # Existing edge d1-m1 and d2-m2 must exist.
            if not G.has_edge(d1, m1):
                return False

            if not G.has_edge(d2, m2):
                continue

            # New edges must not already exist.
            if G.has_edge(d1, m2):
                continue

            if G.has_edge(d2, m1):
                continue

            # New pairs must not be known positives.
            pair1 = convert_pair(d1, m2)
            pair2 = convert_pair(d2, m1)

            if pair1 in known_positive:
                continue

            if pair2 in known_positive:
                continue

            # Perform 2-switch.
            G.remove_edge(d1, m1)
            G.remove_edge(d2, m2)

            G.add_edge(d1, m2)
            G.add_edge(d2, m1)

            return True

    return False


best_bad = None

for restart in range(1, MAX_RESTARTS + 1):

    print(f"\nRestart {restart}/{MAX_RESTARTS}")

    G = build_initial_graph()

    initial_bad = forbidden_edges(G)

    print("Initial forbidden edges:", len(initial_bad))

    attempts = 0

    while attempts < MAX_SWITCH_ATTEMPTS:

        bad = forbidden_edges(G)

        if not bad:
            break

        # Prioritize a random forbidden edge.
        edge = random.choice(bad)

        success = degree_preserving_switch(
            G,
            edge
        )

        attempts += 1

        if not success:
            # Try another restart.
            break

        if attempts % 1000 == 0:
            print(
                "attempts:",
                attempts,
                "remaining forbidden:",
                len(forbidden_edges(G))
            )

    final_bad = forbidden_edges(G)

    print("Final forbidden edges:", len(final_bad))
    print("Switch attempts:", attempts)

    if best_bad is None or len(final_bad) < len(best_bad):
        best_bad = final_bad

    if final_bad:
        continue

    # ---------------------------------------------------------
    # FINAL VALIDATION
    # ---------------------------------------------------------

    edges = [
        convert_pair(u, v)
        for u, v in G.edges()
    ]

    edge_set = set(edges)

    print("\n=== VALIDATION ===")

    # Correct number of edges
    assert len(edges) == required_edges
    assert len(edge_set) == required_edges

    # No known positive leakage
    leakage = edge_set & known_positive
    assert len(leakage) == 0

    # Drug degree validation
    generated_drug_degree = {}

    for d, m in edges:
        generated_drug_degree[d] = (
            generated_drug_degree.get(d, 0) + 1
        )

    # Microbe degree validation
    generated_microbe_degree = {}

    for d, m in edges:
        generated_microbe_degree[m] = (
            generated_microbe_degree.get(m, 0) + 1
        )

    for d in drugs:
        assert generated_drug_degree.get(d, 0) == drug_degree[d]

    for m in microbes:
        assert generated_microbe_degree.get(m, 0) == microbe_degree[m]

    print("Exact drug degree sequence: PASS")
    print("Exact microbe degree sequence: PASS")
    print("Duplicate negatives: 0")
    print("Known-positive leakage: 0")
    print("Negative edges:", len(edges))

    # ---------------------------------------------------------
    # BUILD DATASET
    # ---------------------------------------------------------

    positive_out = pos[
        ["drug_id", "microbe_id"]
    ].copy()

    positive_out["label"] = 1

    negative_out = pd.DataFrame(
        edges,
        columns=["drug_id", "microbe_id"]
    )

    negative_out["label"] = 0

    benchmark = pd.concat(
        [
            positive_out,
            negative_out
        ],
        ignore_index=True
    )

    benchmark = benchmark.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    # Final pair integrity
    assert benchmark.duplicated(
        ["drug_id", "microbe_id"]
    ).sum() == 0

    negative_pairs = set(
        zip(
            negative_out["drug_id"],
            negative_out["microbe_id"]
        )
    )

    assert len(
        negative_pairs & known_positive
    ) == 0

    Path(OUTPUT).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    benchmark.to_csv(
        OUTPUT,
        index=False
    )

    print("\n=== SUCCESS ===")
    print("Saved:", OUTPUT)
    print("Rows:", len(benchmark))
    print(
        "Positive:",
        int((benchmark.label == 1).sum())
    )
    print(
        "Negative:",
        int((benchmark.label == 0).sum())
    )

    break

else:

    print("\n=== FAILED ===")
    print(
        "Could not eliminate all known-positive edges "
        "after the allowed restarts."
    )

    print(
        "Best remaining forbidden edges:",
        len(best_bad) if best_bad is not None else "N/A"
    )

    raise RuntimeError(
        "Exact degree-preserving negative construction failed."
    )
