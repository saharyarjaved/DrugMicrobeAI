import torch
import torch.nn as nn
from torch_geometric.nn import GATConv


class HierarchicalHaGATModel(nn.Module):
    """
    Hierarchical heterogeneous GAT.

    Level 1:
        Cross-type neighbor attention.

    Level 2:
        Learned attention between:
            - self/transformed node information
            - neighbor information

    The final output dimensions remain compatible with EdgeDecoder.
    """

    def __init__(
        self,
        drug_input_dim,
        microbe_input_dim,
        hidden_dim=128,
        output_dim=64,
        heads=4,
        dropout=0.2,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.heads = heads

        hidden_concat_dim = hidden_dim * heads

        # ====================================================
        # Initial node projections
        # ====================================================

        self.drug_self_projection = nn.Linear(
            drug_input_dim,
            hidden_concat_dim,
        )

        self.microbe_self_projection = nn.Linear(
            microbe_input_dim,
            hidden_concat_dim,
        )

        # ====================================================
        # LEVEL 1: Cross-type neighbor attention
        # ====================================================

        self.microbe_to_drug_gat = GATConv(
            (microbe_input_dim, drug_input_dim),
            hidden_dim,
            heads=heads,
            concat=True,
            dropout=dropout,
            add_self_loops=False,
        )

        self.drug_to_microbe_gat = GATConv(
            (drug_input_dim, microbe_input_dim),
            hidden_dim,
            heads=heads,
            concat=True,
            dropout=dropout,
            add_self_loops=False,
        )

        # ====================================================
        # LEVEL 2: Relation attention
        # ====================================================

        self.drug_relation_score = nn.Sequential(
            nn.Linear(hidden_concat_dim, hidden_concat_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_concat_dim // 2, 1),
        )

        self.microbe_relation_score = nn.Sequential(
            nn.Linear(hidden_concat_dim, hidden_concat_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_concat_dim // 2, 1),
        )

        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        # ====================================================
        # Second message-passing stage
        # ====================================================

        self.drug_self_projection_2 = nn.Linear(
            hidden_concat_dim,
            output_dim,
        )

        self.microbe_self_projection_2 = nn.Linear(
            hidden_concat_dim,
            output_dim,
        )

        self.microbe_to_drug_gat_2 = GATConv(
            (hidden_concat_dim, hidden_concat_dim),
            output_dim,
            heads=1,
            concat=False,
            dropout=dropout,
            add_self_loops=False,
        )

        self.drug_to_microbe_gat_2 = GATConv(
            (hidden_concat_dim, hidden_concat_dim),
            output_dim,
            heads=1,
            concat=False,
            dropout=dropout,
            add_self_loops=False,
        )

        # ====================================================
        # Final relation attention
        # ====================================================

        self.drug_relation_score_2 = nn.Sequential(
            nn.Linear(output_dim, output_dim // 2),
            nn.ReLU(),
            nn.Linear(output_dim // 2, 1),
        )

        self.microbe_relation_score_2 = nn.Sequential(
            nn.Linear(output_dim, output_dim // 2),
            nn.ReLU(),
            nn.Linear(output_dim // 2, 1),
        )

    # ========================================================
    # Relation attention
    # ========================================================

    def _relation_attention(
        self,
        self_message,
        neighbor_message,
        scorer,
    ):
        self_score = scorer(self_message)
        neighbor_score = scorer(neighbor_message)

        scores = torch.cat(
            [
                self_score,
                neighbor_score,
            ],
            dim=1,
        )

        attention = torch.softmax(
            scores,
            dim=1,
        )

        self_weight = attention[:, 0:1]
        neighbor_weight = attention[:, 1:2]

        fused = (
            self_weight * self_message
            + neighbor_weight * neighbor_message
        )

        return fused

    # ========================================================
    # Forward
    # ========================================================

    def forward(
        self,
        x_dict,
        edge_index_dict,
        return_attention_weights=False,
    ):
        drug_x = x_dict["drug"]
        microbe_x = x_dict["microbe"]

        drug_microbe_edges = edge_index_dict[
            ("drug", "interacts_with", "microbe")
        ]

        microbe_drug_edges = edge_index_dict[
            ("microbe", "interacts_with", "drug")
        ]

        # ====================================================
        # LEVEL 1
        # ====================================================

        drug_self = self.drug_self_projection(
            drug_x
        )

        microbe_self = self.microbe_self_projection(
            microbe_x
        )

        drug_neighbor = self.microbe_to_drug_gat(
            (microbe_x, drug_x),
            microbe_drug_edges,
        )

        microbe_neighbor = self.drug_to_microbe_gat(
            (drug_x, microbe_x),
            drug_microbe_edges,
        )

        drug_self = self.activation(drug_self)
        microbe_self = self.activation(microbe_self)

        drug_neighbor = self.activation(drug_neighbor)
        microbe_neighbor = self.activation(microbe_neighbor)

        drug_self = self.dropout(drug_self)
        microbe_self = self.dropout(microbe_self)

        drug_neighbor = self.dropout(drug_neighbor)
        microbe_neighbor = self.dropout(microbe_neighbor)

        # ====================================================
        # LEVEL 2
        # ====================================================

        drug_hidden = self._relation_attention(
            drug_self,
            drug_neighbor,
            self.drug_relation_score,
        )

        microbe_hidden = self._relation_attention(
            microbe_self,
            microbe_neighbor,
            self.microbe_relation_score,
        )

        drug_hidden = self.activation(drug_hidden)
        microbe_hidden = self.activation(microbe_hidden)

        drug_hidden = self.dropout(drug_hidden)
        microbe_hidden = self.dropout(microbe_hidden)

        # ====================================================
        # SECOND MESSAGE PASS
        # ====================================================

        drug_self_2 = self.drug_self_projection_2(
            drug_hidden
        )

        microbe_self_2 = self.microbe_self_projection_2(
            microbe_hidden
        )

        drug_neighbor_2 = self.microbe_to_drug_gat_2(
            (microbe_hidden, drug_hidden),
            microbe_drug_edges,
        )

        microbe_neighbor_2 = self.drug_to_microbe_gat_2(
            (drug_hidden, microbe_hidden),
            drug_microbe_edges,
        )

        drug_self_2 = self.activation(drug_self_2)
        microbe_self_2 = self.activation(microbe_self_2)

        drug_neighbor_2 = self.activation(drug_neighbor_2)
        microbe_neighbor_2 = self.activation(microbe_neighbor_2)

        # ====================================================
        # FINAL RELATION ATTENTION
        # ====================================================

        drug_out = self._relation_attention(
            drug_self_2,
            drug_neighbor_2,
            self.drug_relation_score_2,
        )

        microbe_out = self._relation_attention(
            microbe_self_2,
            microbe_neighbor_2,
            self.microbe_relation_score_2,
        )

        drug_out = self.activation(drug_out)
        microbe_out = self.activation(microbe_out)

        return {
            "drug": drug_out,
            "microbe": microbe_out,
        }
