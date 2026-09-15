from src.models.hagat import HaGATModel
from src.models.hierarchical_hagat import HierarchicalHaGATModel
from src.models.hierarchical_hagat_no_relation_attention import (
    HierarchicalHaGATNoRelationAttentionModel,
)
from src.models.hierarchical_hagat_no_second_mp import (
    HierarchicalHaGATNoSecondMPModel,
)
from src.models.edge_decoder import EdgeDecoder


DRUG_INPUT_DIM = 1379
MICROBE_INPUT_DIM = 175

# These MUST match the actual hierarchical-HaGAT training configuration.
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


print("=" * 100)
print("PARAMETER COUNT ANALYSIS")
print("=" * 100)

print()
print(
    f"{'Model':40s}"
    f"{'Model Params':>18s}"
    f"{'Trainable':>18s}"
    f"{'Model + Decoder':>22s}"
)
print("-" * 100)

for name, model in models.items():
    total, trainable = count_parameters(model)

    print(
        f"{name:40s}"
        f"{total:18,d}"
        f"{trainable:18,d}"
        f"{total + decoder_total:22,d}"
    )

print("-" * 100)

print(
    f"{'EdgeDecoder':40s}"
    f"{decoder_total:18,d}"
    f"{decoder_trainable:18,d}"
)

print()
print("Decoder configuration:")
print("  Input embedding dimension :", OUTPUT_DIM)
print("  Architecture             : 128 -> 64 -> 1")
print()
print("Done.")
