import os
import numpy as np
import pandas as pd
import torch

from src.data.build_hagat_graph import build_hagat_graph
from src.models.hierarchical_hagat import HierarchicalHaGATModel
from src.models.edge_decoder import EdgeDecoder


NUM_DRUGS = 1379
NUM_MICROBES = 175

TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"

SEEDS = [42, 52, 62, 72, 82]

OUTPUT_PATH = "results/hierarchical_hagat_test_error_analysis.csv"


def load_model(seed, device):
    model = HierarchicalHaGATModel(
        drug_input_dim=NUM_DRUGS,
        microbe_input_dim=NUM_MICROBES,
        hidden_dim=256,
        output_dim=64,
        heads=4,
        dropout=0.2,
    ).to(device)

    decoder = EdgeDecoder(
        embedding_dim=64,
    ).to(device)

    model_path = (
        f"saved_models/"
        f"best_hierarchical_hagat_clean_seed_{seed}_model.pth"
    )

    checkpoint = torch.load(
        model_path,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint["hierarchical_hagat_state_dict"]
    )

    decoder.load_state_dict(
        checkpoint["decoder_state_dict"]
    )

    model.eval()
    decoder.eval()

    return model, decoder


def main():
    device = torch.device("cpu")

    print("=" * 70)
    print("HIERARCHICAL-HaGAT TEST ERROR ANALYSIS")
    print("=" * 70)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    print(f"Train: {len(train_df)}")
    print(f"Test:  {len(test_df)}")
    print()

    graph = build_hagat_graph(
        TRAIN_PATH,
        num_drugs=NUM_DRUGS,
        num_microbes=NUM_MICROBES,
    )

    x_dict = {
        key: value.to(device)
        for key, value in graph.x_dict.items()
    }

    edge_index_dict = {
        key: value.to(device)
        for key, value in graph.edge_index_dict.items()
    }

    drug_idx = torch.tensor(
        test_df["drug_id"].values,
        dtype=torch.long,
        device=device,
    )

    microbe_idx = torch.tensor(
        test_df["microbe_id"].values,
        dtype=torch.long,
        device=device,
    )

    all_predictions = {}

    for seed in SEEDS:
        print(f"Loading seed {seed}...")

        model, decoder = load_model(
            seed,
            device,
        )

        with torch.no_grad():
            embeddings = model(
                x_dict,
                edge_index_dict,
            )

            logits = decoder(
                embeddings["drug"][drug_idx],
                embeddings["microbe"][microbe_idx],
            ).view(-1)

            probs = torch.sigmoid(
                logits
            ).cpu().numpy()

        all_predictions[
            f"seed_{seed}"
        ] = probs

        print(
            f"  Mean probability: "
            f"{probs.mean():.4f}"
        )

    result = test_df.copy()

    for seed in SEEDS:
        result[f"prob_seed_{seed}"] = all_predictions[
            f"seed_{seed}"
        ]

    probability_columns = [
        f"prob_seed_{seed}"
        for seed in SEEDS
    ]

    result["prob_mean"] = result[
        probability_columns
    ].mean(axis=1)

    result["prob_std"] = result[
        probability_columns
    ].std(axis=1)

    # --------------------------------------------------------
    # Seed-wise binary predictions at 0.50
    # --------------------------------------------------------

    prediction_columns = []

    for seed in SEEDS:
        col = f"pred_seed_{seed}"

        result[col] = (
            result[f"prob_seed_{seed}"] >= 0.50
        ).astype(int)

        prediction_columns.append(col)

    result["positive_votes"] = result[
        prediction_columns
    ].sum(axis=1)

    result["negative_votes"] = (
        len(SEEDS)
        - result["positive_votes"]
    )

    result["true_label"] = result["label"].astype(int)

    # --------------------------------------------------------
    # Error categories using mean prediction
    # --------------------------------------------------------

    result["mean_pred_0.50"] = (
        result["prob_mean"] >= 0.50
    ).astype(int)

    result["error_type"] = "correct"

    result.loc[
        (result["true_label"] == 1)
        & (result["mean_pred_0.50"] == 0),
        "error_type",
    ] = "false_negative"

    result.loc[
        (result["true_label"] == 0)
        & (result["mean_pred_0.50"] == 1),
        "error_type",
    ] = "false_positive"

    # --------------------------------------------------------
    # Consistency
    # --------------------------------------------------------

    result["prediction_consistency"] = (
        result["positive_votes"].apply(
            lambda x: max(x, len(SEEDS) - x)
            / len(SEEDS)
        )
    )

    # --------------------------------------------------------
    # Difficulty score
    #
    # Distance from 0.50 + seed disagreement
    # --------------------------------------------------------

    result["distance_from_0.50"] = (
        result["prob_mean"] - 0.50
    ).abs()

    result["difficulty_score"] = (
        1.0
        - result["distance_from_0.50"]
    ) * (
        1.0
        - result["prediction_consistency"]
        + 0.2
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    result.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print()
    print("=" * 70)
    print("ERROR SUMMARY")
    print("=" * 70)

    print(
        "False negatives: "
        f"{(result['error_type'] == 'false_negative').sum()}"
    )

    print(
        "False positives: "
        f"{(result['error_type'] == 'false_positive').sum()}"
    )

    print(
        "Correct: "
        f"{(result['error_type'] == 'correct').sum()}"
    )

    print()
    print(
        "Most difficult pairs:"
    )

    difficult = result.sort_values(
        "difficulty_score",
        ascending=False,
    ).head(20)

    print(
        difficult[
            [
                "drug_id",
                "microbe_id",
                "label",
                "prob_mean",
                "prob_std",
                "positive_votes",
                "error_type",
                "difficulty_score",
            ]
        ].to_string(index=False)
    )

    print()
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    main()
