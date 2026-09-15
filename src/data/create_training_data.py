import pandas as pd
import torch


def create_training_dataset(csv_path, num_drugs, num_microbes):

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

    drug_ids = torch.tensor(
        df["drug_id"].to_numpy(),
        dtype=torch.long,
    )

    microbe_ids = torch.tensor(
        df["microbe_id"].to_numpy(),
        dtype=torch.long,
    )

    labels = torch.tensor(
        df["label"].to_numpy(),
        dtype=torch.float32,
    )

    # --------------------------------------------------
    # Validate
    # --------------------------------------------------

    if drug_ids.numel() == 0:
        raise ValueError("Training dataset is empty.")

    if drug_ids.min() < 0 or drug_ids.max() >= num_drugs:
        raise ValueError("Drug ID outside expected range.")

    if microbe_ids.min() < 0 or microbe_ids.max() >= num_microbes:
        raise ValueError("Microbe ID outside expected range.")

    unique_labels = set(labels.tolist())

    if not unique_labels.issubset({0.0, 1.0}):
        raise ValueError(
            f"Unexpected labels found: {unique_labels}"
        )

    print("\nTraining dataset:")
    print(f"Total samples : {len(df)}")
    print(f"Positive      : {(labels == 1).sum().item()}")
    print(f"Negative      : {(labels == 0).sum().item()}")

    return (
        drug_ids,
        microbe_ids,
        labels,
    )