from src.models.gcn import GCNModel
from src.models.gat import GATModel
from src.models.hagat import HaGATModel
from src.models.hierarchical_hagat import HierarchicalHaGATModel
from src.models.hierarchical_hagat_no_relation_attention import (
    HierarchicalHaGATNoRelationAttentionModel,
)
from src.models.hierarchical_hagat_no_second_mp import (
    HierarchicalHaGATNoSecondMPModel,
)
from src.models.edge_decoder import EdgeDecoder


GRAPH_INPUT_DIM = 1554
DRUG_INPUT_DIM = 1379
MICROBE_INPUT_DIM = 175

HIDDEN_DIM = 256
OUTPUT_DIM = 64
HEADS = 4


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
    return total, trainable


models = {
    "GCN": GCNModel(
        input_dim=GRAPH_INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=OUTPUT_DIM,
    ),

    "GAT": GATModel(
        input_dim=GRAPH_INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=OUTPUT_DIM,
        heads=HEADS,
    ),

    "HaGAT": HaGATModel(
        drug_input_dim=DRUG_INPUT_DIM,
        microbe_input_dim=MICROBE_INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=OUTPUT_DIM,
        heads=HEADS,
    ),

    "Hierarchical-HaGAT": HierarchicalHaGATModel(
        drug_input_dim=DRUG_INPUT_DIM,
        microbe_input_dim=MICROBE_INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=OUTPUT_DIM,
        heads=HEADS,
        dropout=0.2,
    ),

    "H-HaGAT - Relation Attention": (
        HierarchicalHaGATNoRelationAttentionModel(
            drug_input_dim=DRUG_INPUT_DIM,
            microbe_input_dim=MICROBE_INPUT_DIM,
            hidden_dim=HIDDEN_DIM,
            output_dim=OUTPUT_DIM,
            heads=HEADS,
            dropout=0.2,
        )
    ),

    "H-HaGAT - Second MP": (
        HierarchicalHaGATNoSecondMPModel(
            drug_input_dim=DRUG_INPUT_DIM,
            microbe_input_dim=MICROBE_INPUT_DIM,
            hidden_dim=HIDDEN_DIM,
            output_dim=OUTPUT_DIM,
            heads=HEADS,
            dropout=0.2,
        )
    ),
}


decoder = EdgeDecoder(OUTPUT_DIM)
decoder_total, decoder_trainable = count_parameters(decoder)


print("=" * 110)
print("COMPLETE 6-MODEL PARAMETER FAIRNESS ANALYSIS")
print("=" * 110)

print()
print(
    f"{'Model':40s}"
    f"{'Model Params':>18s}"
    f"{'Trainable':>18s}"
    f"{'Decoder':>15s}"
    f"{'Total Params':>20s}"
)
print("-" * 110)

counts = {}

for name, model in models.items():
    total, trainable = count_parameters(model)
    total_with_decoder = total + decoder_total

    counts[name] = {
        "model_params": total,
        "trainable_params": trainable,
        "decoder_params": decoder_total,
        "total_params": total_with_decoder,
    }

    print(
        f"{name:40s}"
        f"{total:18,d}"
        f"{trainable:18,d}"
        f"{decoder_total:15,d}"
        f"{total_with_decoder:20,d}"
    )

print("-" * 110)

print(
    f"{'EdgeDecoder':40s}"
    f"{'':18s}"
    f"{'':18s}"
    f"{decoder_total:15,d}"
    f"{decoder_total:20,d}"
)

# ============================================================
# Performance values from canonical 5-seed analysis
# ============================================================

performance = {
    "GCN": 0.933846,
    "GAT": 0.938289,
    "HaGAT": 0.935551,
    "Hierarchical-HaGAT": 0.941258,
    "H-HaGAT - Relation Attention": 0.941993,
    "H-HaGAT - Second MP": 0.938145,
}

print()
print("=" * 110)
print("PARAMETERS VS MEAN ROC-AUC")
print("=" * 110)

print()
print(
    f"{'Model':40s}"
    f"{'Total Params':>20s}"
    f"{'ROC-AUC':>15s}"
    f"{'ROC / 1M Params':>22s}"
)
print("-" * 110)

for name in performance:
    total_params = counts[name]["total_params"]
    roc = performance[name]

    roc_per_million = roc / (total_params / 1_000_000)

    print(
        f"{name:40s}"
        f"{total_params:20,d}"
        f"{roc:15.6f}"
        f"{roc_per_million:22.6f}"
    )

print()
print("Done.")
