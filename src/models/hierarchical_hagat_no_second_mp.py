import torch
import torch.nn as nn
from torch_geometric.nn import GATConv


class HierarchicalHaGATNoSecondMPModel(nn.Module):
    """
    Ablation of Hierarchical-HaGAT.

    Removed:
        - Second message-passing stage
        - Final relation attention

    Retained:
        - Initial self projections
        - Level-1 cross-type GAT
        - Level-1 relation attention
        - Final projection to output_dim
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

        hidden_concat_dim = hidden_dim * heads

        # ====================================================
        # INITIAL NODE PROJECTIONS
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
        # LEVEL 1: CROSS-TYPE GAT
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
        # LEVEL 1 RELATION ATTENTION
        # ====================================================

        self.drug_relation_score = nn.Sequential(
            nn.Linear(
                hidden_concat_dim,
                hidden_concat_dim // 2,
            ),
            nn.ReLU(),
            nn.Linear(
                hidden_concat_dim // 2,
                1,
            ),
        )

        self.microbe_relation_score = nn.Sequential(
            nn.Linear(
                hidden_concat_dim,
                hidden_concat_dim // 2,
            ),
            nn.ReLU(),
            nn.Linear(
                hidden_concat_dim // 2,
                1,
            ),
        )

        # ====================================================
        # FINAL PROJECTION
        # ====================================================

        self.drug_output_projection = nn.Linear(
            hidden_concat_dim,
            output_dim,
        )

        self.microbe_output_projection = nn.Linear(
            hidden_concat_dim,
            output_dim,
        )

        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    # ========================================================
    # RELATION ATTENTION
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
    # FORWARD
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
        # LEVEL 1 RELATION ATTENTION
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

        drug_hidden = self.activation(
            drug_hidden
        )

        microbe_hidden = self.activation(
            microbe_hidden
        )

        drug_hidden = self.dropout(
            drug_hidden
        )

        microbe_hidden = self.dropout(
            microbe_hidden
        )

        # ====================================================
        # DIRECT OUTPUT PROJECTION
        # ====================================================

        drug_out = self.drug_output_projection(
            drug_hidden
        )

        microbe_out = self.microbe_output_projection(
            microbe_hidden
        )

        drug_out = self.activation(drug_out)
        microbe_out = self.activation(microbe_out)

        return {
            "drug": drug_out,
            "microbe": microbe_out,
        }
