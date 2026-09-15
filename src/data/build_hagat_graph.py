import pandas as pd
import torch
from torch_geometric.data import HeteroData


def build_hagat_graph(
    csv_path,
    num_drugs=1379,
    num_microbes=175,
):
    """
    Build the training graph using ONLY known positive interactions.

    Negative/unobserved pairs are NOT added to the graph.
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

    # --------------------------------------------------
    # Only observed positive interactions become graph edges
    # --------------------------------------------------

    positive_df = df[df["label"] == 1].copy()

    if positive_df.empty:
        raise ValueError(
            "No positive interactions found in graph dataset."
        )

    # --------------------------------------------------
    # Validate ID ranges
    # --------------------------------------------------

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

    # --------------------------------------------------
    # Edge indices
    # --------------------------------------------------

    drug_indices = torch.tensor(
        positive_df["drug_id"].to_numpy(),
        dtype=torch.long,
    )

    microbe_indices = torch.tensor(
        positive_df["microbe_id"].to_numpy(),
        dtype=torch.long,
    )

    drug_to_microbe_edge_index = torch.stack(
        [drug_indices, microbe_indices],
        dim=0,
    )

    microbe_to_drug_edge_index = torch.stack(
        [microbe_indices, drug_indices],
        dim=0,
    )

    # --------------------------------------------------
    # Heterogeneous graph
    # --------------------------------------------------

    data = HeteroData()

    # Identity features
    data["drug"].x = torch.eye(
        num_drugs,
        dtype=torch.float32,
    )

    data["microbe"].x = torch.eye(
        num_microbes,
        dtype=torch.float32,
    )

    # Drug -> Microbe
    data[
        "drug",
        "interacts_with",
        "microbe",
    ].edge_index = drug_to_microbe_edge_index

    # Microbe -> Drug
    data[
        "microbe",
        "interacts_with",
        "drug",
    ].edge_index = microbe_to_drug_edge_index

    # --------------------------------------------------
    # Metadata
    # --------------------------------------------------

    data.num_drugs = num_drugs
    data.num_microbes = num_microbes

    print("\n" + "=" * 60)
    print("HaGAT Training Graph")
    print("=" * 60)

    print(f"Drug Nodes              : {num_drugs}")
    print(f"Microbe Nodes           : {num_microbes}")
    print(f"Positive Graph Edges    : {len(positive_df)}")
    print(f"Negative Rows Excluded  : {(df['label'] == 0).sum()}")

    print("=" * 60)

    return data