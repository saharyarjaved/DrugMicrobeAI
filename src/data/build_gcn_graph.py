import pandas as pd
import torch
from torch_geometric.data import Data


def build_gcn_graph(
    csv_path,
    num_drugs=1379,
    num_microbes=175,
):
    """
    Build the GCN training graph using only positive
    observed interactions from the supplied split.

    Negative/unobserved pairs are excluded from graph topology.
    """

    df = pd.read_csv(csv_path)

    required_columns = {
        "drug_id",
        "microbe_id",
        "label",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    # Only positive interactions become graph edges.
    positive_df = df[df["label"] == 1].copy()

    if positive_df.empty:
        raise ValueError(
            "No positive interactions found."
        )

    # Validate IDs.
    if positive_df["drug_id"].min() < 0:
        raise ValueError("Negative drug_id detected.")

    if positive_df["drug_id"].max() >= num_drugs:
        raise ValueError(
            f"drug_id {positive_df['drug_id'].max()} "
            f">= num_drugs {num_drugs}"
        )

    if positive_df["microbe_id"].min() < 0:
        raise ValueError("Negative microbe_id detected.")

    if positive_df["microbe_id"].max() >= num_microbes:
        raise ValueError(
            f"microbe_id {positive_df['microbe_id'].max()} "
            f">= num_microbes {num_microbes}"
        )

    # --------------------------------------------------------
    # Convert heterogeneous IDs into one combined node space.
    # Drugs:    0 ... num_drugs-1
    # Microbes: num_drugs ... num_drugs+num_microbes-1
    # --------------------------------------------------------

    drug_indices = torch.tensor(
        positive_df["drug_id"].to_numpy(),
        dtype=torch.long,
    )

    microbe_indices = torch.tensor(
        positive_df["microbe_id"].to_numpy(),
        dtype=torch.long,
    ) + num_drugs

    # Drug -> Microbe
    edge_index_forward = torch.stack(
        [
            drug_indices,
            microbe_indices,
        ],
        dim=0,
    )

    # Microbe -> Drug
    edge_index_reverse = edge_index_forward.flip(0)

    # Undirected bipartite graph.
    edge_index = torch.cat(
        [
            edge_index_forward,
            edge_index_reverse,
        ],
        dim=1,
    )

    total_nodes = num_drugs + num_microbes

    # Identity features.
    x = torch.eye(
        total_nodes,
        dtype=torch.float32,
    )

    data = Data(
        x=x,
        edge_index=edge_index,
    )

    data.num_drugs = num_drugs
    data.num_microbes = num_microbes
    data.total_nodes = total_nodes

    print("\n" + "=" * 60)
    print("GCN Training Graph")
    print("=" * 60)
    print(f"Drug Nodes             : {num_drugs}")
    print(f"Microbe Nodes          : {num_microbes}")
    print(f"Positive Interactions  : {len(positive_df)}")
    print(f"Negative Rows Excluded : {(df['label'] == 0).sum()}")
    print(f"Total Graph Nodes      : {total_nodes}")
    print(f"Graph Edges            : {edge_index.shape[1]}")
    print("=" * 60)

    return data