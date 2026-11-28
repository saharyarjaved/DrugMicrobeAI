
import pandas as pd
import numpy as np
from pathlib import Path
import networkx as nx
from scipy.stats import ks_2samp, wasserstein_distance

ROOT = Path(__file__).resolve().parents[2]

TRAIN = ROOT / "data" / "processed" / "train.csv"
DP = ROOT / "data" / "processed" / "degree_preserving" / "train.csv"

OUT = ROOT / "results" / "degree_preserving_topology_audit.csv"


def build_positive_graph(df):
    G = nx.Graph()

    drugs = sorted(df["drug_id"].unique())
    microbes = sorted(df["microbe_id"].unique())

    drug_nodes = [f"D_{x}" for x in drugs]
    microbe_nodes = [f"M_{x}" for x in microbes]

    G.add_nodes_from(drug_nodes, bipartite=0)
    G.add_nodes_from(microbe_nodes, bipartite=1)

    G.add_edges_from(
        (f"D_{d}", f"M_{m}")
        for d, m in zip(df["drug_id"], df["microbe_id"])
    )

    return G


def edge_scores(reference_graph, edges):

    G = reference_graph

    drug_nodes = [
        n for n in G.nodes()
        if n.startswith("D_")
    ]

    microbe_nodes = [
        n for n in G.nodes()
        if n.startswith("M_")
    ]

    drug_deg = dict(G.degree(drug_nodes))
    microbe_deg = dict(G.degree(microbe_nodes))

    preferential_attachment = []
    shared_drug_2hop = []
    shared_microbe_2hop = []
    resource_allocation = []
    adamic_adar = []

    for d, m in edges:

        dn = f"D_{d}"
        mn = f"M_{m}"

        # -------------------------------------------------
        # First-order degree product
        # -------------------------------------------------

        preferential_attachment.append(
            drug_deg.get(dn, 0) *
            microbe_deg.get(mn, 0)
        )

        # -------------------------------------------------
        # Same-side 2-hop overlap
        # -------------------------------------------------

        drug_neighbor_microbes = set(
            G.neighbors(dn)
        )

        microbe_neighbor_drugs = set(
            G.neighbors(mn)
        )

        # Other drugs sharing at least one microbe
        related_drugs = set()

        for microbe in drug_neighbor_microbes:
            related_drugs.update(
                G.neighbors(microbe)
            )

        related_drugs.discard(dn)

        shared_drug_2hop.append(
            len(
                related_drugs.intersection(
                    microbe_neighbor_drugs
                )
            )
        )

        # Other microbes sharing at least one drug
        related_microbes = set()

        for drug in microbe_neighbor_drugs:
            related_microbes.update(
                G.neighbors(drug)
            )

        related_microbes.discard(mn)

        shared_microbe_2hop.append(
            len(
                related_microbes.intersection(
                    drug_neighbor_microbes
                )
            )
        )

        # -------------------------------------------------
        # Resource allocation / Adamic-Adar
        # through shared drugs
        # -------------------------------------------------

        ra = 0.0
        aa = 0.0

        for common_drug in (
            related_drugs.intersection(
                microbe_neighbor_drugs
            )
        ):

            deg = G.degree(common_drug)

            if deg > 0:
                ra += 1.0 / deg

            if deg > 1:
                aa += 1.0 / np.log(deg)

        resource_allocation.append(ra)
        adamic_adar.append(aa)

    return {
        "preferential_attachment":
            np.asarray(preferential_attachment),

        "shared_drug_2hop":
            np.asarray(shared_drug_2hop),

        "shared_microbe_2hop":
            np.asarray(shared_microbe_2hop),

        "resource_allocation":
            np.asarray(resource_allocation),

        "adamic_adar":
            np.asarray(adamic_adar),
    }


print("=== REFERENCE-GRAPH TOPOLOGY AUDIT ===")

canonical = pd.read_csv(TRAIN)
degree_preserving = pd.read_csv(DP)

positive = canonical[
    canonical["label"] == 1
][["drug_id", "microbe_id"]].copy()

random_negative = canonical[
    canonical["label"] == 0
][["drug_id", "microbe_id"]].copy()

dp_negative = degree_preserving[
    degree_preserving["label"] == 0
][["drug_id", "microbe_id"]].copy()

print(f"Positive edges: {len(positive)}")
print(f"Random negatives: {len(random_negative)}")
print(f"Degree-preserving negatives: {len(dp_negative)}")

# ---------------------------------------------------------
# SAME positive training graph for ALL evaluations
# ---------------------------------------------------------

reference = build_positive_graph(positive)

random_edges = list(
    zip(
        random_negative["drug_id"],
        random_negative["microbe_id"]
    )
)

dp_edges = list(
    zip(
        dp_negative["drug_id"],
        dp_negative["microbe_id"]
    )
)

positive_edges = list(
    zip(
        positive["drug_id"],
        positive["microbe_id"]
    )
)

positive_scores = edge_scores(
    reference,
    positive_edges
)

random_scores = edge_scores(
    reference,
    random_edges
)

dp_scores = edge_scores(
    reference,
    dp_edges
)

rows = []

for metric in positive_scores:

    p = positive_scores[metric]
    r = random_scores[metric]
    d = dp_scores[metric]

    test = ks_2samp(r, d)

    rows.append({
        "metric": metric,

        "positive_mean": p.mean(),
        "random_negative_mean": r.mean(),
        "degree_preserving_negative_mean": d.mean(),

        "positive_median": np.median(p),
        "random_negative_median": np.median(r),
        "degree_preserving_negative_median": np.median(d),

        "random_vs_dp_ks": test.statistic,
        "random_vs_dp_ks_p": test.pvalue,

        "random_vs_dp_wasserstein":
            wasserstein_distance(r, d),
    })

result = pd.DataFrame(rows)

print()
print("=== TOPOLOGY SCORES ON SAME POSITIVE REFERENCE GRAPH ===")
print(result.to_string(index=False))

# ---------------------------------------------------------
# Degree-pair distribution
# ---------------------------------------------------------

reference_drug_degree = dict(
    reference.degree(
        n for n in reference.nodes()
        if n.startswith("D_")
    )
)

reference_microbe_degree = dict(
    reference.degree(
        n for n in reference.nodes()
        if n.startswith("M_")
    )
)


def degree_pairs(edges):

    pairs = []

    for d, m in edges:

        pairs.append((
            reference_drug_degree[f"D_{d}"],
            reference_microbe_degree[f"M_{m}"]
        ))

    return pd.Series(
        [f"{a}x{b}" for a, b in pairs]
    ).value_counts(normalize=True)


p_pos = degree_pairs(positive_edges)
p_random = degree_pairs(random_edges)
p_dp = degree_pairs(dp_edges)

all_pairs = sorted(
    set(p_pos.index)
    | set(p_random.index)
    | set(p_dp.index)
)

pair_rows = []

for pair in all_pairs:

    pair_rows.append({
        "degree_pair": pair,
        "positive_fraction":
            p_pos.get(pair, 0.0),
        "random_negative_fraction":
            p_random.get(pair, 0.0),
        "degree_preserving_fraction":
            p_dp.get(pair, 0.0),
    })

pair_result = pd.DataFrame(pair_rows)

pair_result["random_abs_diff"] = (
    pair_result["random_negative_fraction"]
    - pair_result["positive_fraction"]
).abs()

pair_result["degree_preserving_abs_diff"] = (
    pair_result["degree_preserving_fraction"]
    - pair_result["positive_fraction"]
).abs()

print()
print("=== DEGREE-PAIR STRUCTURE ===")

print(
    f"Random total absolute deviation: "
    f"{pair_result['random_abs_diff'].sum():.6f}"
)

print(
    f"Degree-preserving total absolute deviation: "
    f"{pair_result['degree_preserving_abs_diff'].sum():.6f}"
)

# ---------------------------------------------------------
# Save
# ---------------------------------------------------------

OUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

result.to_csv(
    OUT,
    index=False
)

pair_out = (
    ROOT
    / "results"
    / "degree_preserving_degree_pair_audit.csv"
)

pair_result.to_csv(
    pair_out,
    index=False
)

print()
print(f"Saved: {OUT}")
print(f"Saved: {pair_out}")
print("REFERENCE-GRAPH TOPOLOGY AUDIT: COMPLETE")
