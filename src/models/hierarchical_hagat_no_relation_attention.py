import torch
import torch.nn as nn
from torch_geometric.nn import GATConv


class HierarchicalHaGATNoRelationAttentionModel(nn.Module):
    """
    Ablation of Hierarchical-HaGAT.

    Removed:
        - Level-2 learned relation attention
        - Final learned relation attention

    Replaced with fixed 50/50 fusion:
        0.5 * self_message + 0.5 * neighbor_message

    All message-passing layers remain unchanged.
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

        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        # ====================================================
        # SECOND MESSAGE-PASSING STAGE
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

    # ========================================================
    # FIXED FUSION -- NO LEARNED RELATION ATTENTION
    # ========================================================

    @staticmethod
    def _fixed_fusion(self_message, neighbor_message):
        return 0.5 * self_message + 0.5 * neighbor_message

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

        drug_self = self.drug_self_projection(drug_x)
        microbe_self = self.microbe_self_projection(microbe_x)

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
        # FIXED FUSION
        # ====================================================

        drug_hidden = self._fixed_fusion(
            drug_self,
            drug_neighbor,
        )

        microbe_hidden = self._fixed_fusion(
            microbe_self,
            microbe_neighbor,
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
        # FINAL FIXED FUSION
        # ====================================================

        drug_out = self._fixed_fusion(
            drug_self_2,
            drug_neighbor_2,
        )

        microbe_out = self._fixed_fusion(
            microbe_self_2,
            microbe_neighbor_2,
        )

        drug_out = self.activation(drug_out)
        microbe_out = self.activation(microbe_out)

        return {
            "drug": drug_out,
            "microbe": microbe_out,
        }
