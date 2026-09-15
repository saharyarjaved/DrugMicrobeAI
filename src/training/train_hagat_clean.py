import os
import sys
import numpy as np
import pandas as pd
import torch
from torch.optim import Adam
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from src.config import (
    DEVICE,
    HIDDEN_DIM,
    OUTPUT_DIM,
    LEARNING_RATE,
    EPOCHS,
)

from src.utils.seed import set_seed

from src.data.build_hagat_graph import build_hagat_graph
from src.data.create_training_data import create_training_dataset

from src.models.hagat import HaGATModel
from src.models.edge_decoder import EdgeDecoder


# ============================================================
# Configuration
# ============================================================

TRAIN_CSV = "data/processed/train.csv"
VAL_CSV = "data/processed/val.csv"
TEST_CSV = "data/processed/test.csv"

NUM_DRUGS = 1379
NUM_MICROBES = 175

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42

MODEL_PATH = f"saved_models/best_hagat_clean_seed_{SEED}_model.pth"
RESULT_PATH = f"results/hagat_clean_seed_{SEED}_metrics.csv"


# ============================================================
# Seed
# ============================================================

set_seed(SEED)


# ============================================================
# Device
# ============================================================

device = DEVICE


print("\n" + "=" * 70)
print("HaGAT Research Training")
print("=" * 70)
print(f"Device       : {device}")
print(f"Seed         : {SEED}")
print(f"Drugs        : {NUM_DRUGS}")
print(f"Microbes     : {NUM_MICROBES}")
print(f"Train file   : {TRAIN_CSV}")
print(f"Validation   : {VAL_CSV}")
print(f"Test file    : {TEST_CSV}")
print("=" * 70)


# ============================================================
# Helper: load evaluation dataset
# ============================================================

def load_edge_dataset(csv_path):
    df = pd.read_csv(csv_path)

    required_columns = {
        "drug_id",
        "microbe_id",
        "label",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{csv_path} is missing columns: {sorted(missing)}"
        )

    drug_ids = torch.tensor(
        df["drug_id"].to_numpy(),
        dtype=torch.long,
        device=device,
    )

    microbe_ids = torch.tensor(
        df["microbe_id"].to_numpy(),
        dtype=torch.long,
        device=device,
    )

    labels = torch.tensor(
        df["label"].to_numpy(),
        dtype=torch.float32,
        device=device,
    )

    return drug_ids, microbe_ids, labels


# ============================================================
# Helper: evaluate model
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    decoder,
    graph,
    drug_ids,
    microbe_ids,
    labels,
):
    model.eval()
    decoder.eval()

    embeddings = model(
        graph.x_dict,
        graph.edge_index_dict,
    )

    drug_embeddings = embeddings["drug"]
    microbe_embeddings = embeddings["microbe"]

    selected_drug_embeddings = drug_embeddings[drug_ids]
    selected_microbe_embeddings = microbe_embeddings[microbe_ids]

    logits = decoder(
        selected_drug_embeddings,
        selected_microbe_embeddings,
    ).squeeze(-1)

    probabilities = torch.sigmoid(logits)

    y_true = labels.detach().cpu().numpy()
    y_prob = probabilities.detach().cpu().numpy()

    # ROC-AUC
    roc_auc = roc_auc_score(
        y_true,
        y_prob,
    )

    # PR-AUC / Average Precision
    pr_auc = average_precision_score(
        y_true,
        y_prob,
    )

    # Default threshold
    y_pred = (y_prob >= 0.5).astype(int)

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "probabilities": y_prob,
        "labels": y_true,
    }


# ============================================================
# Helper: find validation-optimal F1 threshold
# ============================================================

def find_best_threshold(y_true, y_prob):
    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in np.arange(0.05, 0.96, 0.01):
        y_pred = (y_prob >= threshold).astype(int)

        score = f1_score(
            y_true,
            y_pred,
            zero_division=0,
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    return best_threshold, best_f1


# ============================================================
# Build graph
# IMPORTANT:
# Only positive TRAIN edges become graph edges.
# ============================================================

graph = build_hagat_graph(
    TRAIN_CSV,
    num_drugs=NUM_DRUGS,
    num_microbes=NUM_MICROBES,
)

graph = graph.to(device)


# ============================================================
# Training dataset
# Uses FIXED train.csv labels.
# No additional negative sampling.
# ============================================================

train_drug_ids, train_microbe_ids, train_labels = (
    create_training_dataset(
        TRAIN_CSV,
        num_drugs=NUM_DRUGS,
        num_microbes=NUM_MICROBES,
    )
)

train_drug_ids = train_drug_ids.long().to(device)
train_microbe_ids = train_microbe_ids.long().to(device)
train_labels = train_labels.float().to(device)


# ============================================================
# Validation dataset
# ============================================================

val_drug_ids, val_microbe_ids, val_labels = load_edge_dataset(
    VAL_CSV
)


# ============================================================
# Test dataset
# ============================================================

test_drug_ids, test_microbe_ids, test_labels = load_edge_dataset(
    TEST_CSV
)


# ============================================================
# Safety Checks
# ============================================================

for name, ids, maximum in [
    ("train drug", train_drug_ids, NUM_DRUGS),
    ("val drug", val_drug_ids, NUM_DRUGS),
    ("test drug", test_drug_ids, NUM_DRUGS),
]:
    if ids.numel() == 0:
        raise ValueError(f"{name} IDs are empty.")

    if ids.min().item() < 0 or ids.max().item() >= maximum:
        raise ValueError(
            f"{name} ID out of range."
        )


for name, ids, maximum in [
    ("train microbe", train_microbe_ids, NUM_MICROBES),
    ("val microbe", val_microbe_ids, NUM_MICROBES),
    ("test microbe", test_microbe_ids, NUM_MICROBES),
]:
    if ids.numel() == 0:
        raise ValueError(f"{name} IDs are empty.")

    if ids.min().item() < 0 or ids.max().item() >= maximum:
        raise ValueError(
            f"{name} ID out of range."
        )


# ============================================================
# Dataset summary
# ============================================================

print("\n" + "=" * 70)
print("Dataset Summary")
print("=" * 70)

print(
    f"Train : {len(train_labels)} "
    f"(positive={(train_labels == 1).sum().item()}, "
    f"negative={(train_labels == 0).sum().item()})"
)

print(
    f"Val   : {len(val_labels)} "
    f"(positive={(val_labels == 1).sum().item()}, "
    f"negative={(val_labels == 0).sum().item()})"
)

print(
    f"Test  : {len(test_labels)} "
    f"(positive={(test_labels == 1).sum().item()}, "
    f"negative={(test_labels == 0).sum().item()})"
)

print(
    f"Graph positive edges : "
    f"{graph['drug', 'interacts_with', 'microbe'].edge_index.shape[1]}"
)

print("=" * 70)


# ============================================================
# Build model
# ============================================================

model = HaGATModel(
    drug_input_dim=graph["drug"].x.shape[1],
    microbe_input_dim=graph["microbe"].x.shape[1],
    hidden_dim=HIDDEN_DIM,
    output_dim=OUTPUT_DIM,
    heads=4,
).to(device)


# ============================================================
# Decoder
# ============================================================

decoder = EdgeDecoder(
    OUTPUT_DIM
).to(device)


# ============================================================
# Optimizer
# ============================================================

optimizer = Adam(
    list(model.parameters()) +
    list(decoder.parameters()),
    lr=LEARNING_RATE,
)


# ============================================================
# Loss
# ============================================================

criterion = torch.nn.BCEWithLogitsLoss()


# ============================================================
# Save directories
# ============================================================

os.makedirs(
    "saved_models",
    exist_ok=True,
)

os.makedirs(
    "results",
    exist_ok=True,
)


# ============================================================
# Best validation checkpoint
# ============================================================

best_val_pr_auc = -float("inf")
best_checkpoint = None


# ============================================================
# Training
# ============================================================

print("\n" + "=" * 70)
print("Training Started")
print("=" * 70)


for epoch in range(1, EPOCHS + 1):

    # --------------------------------------------------------
    # Training mode
    # --------------------------------------------------------

    model.train()
    decoder.train()

    optimizer.zero_grad()

    # --------------------------------------------------------
    # Graph forward pass
    # --------------------------------------------------------

    embeddings = model(
        graph.x_dict,
        graph.edge_index_dict,
    )

    drug_embeddings = embeddings["drug"]
    microbe_embeddings = embeddings["microbe"]

    # --------------------------------------------------------
    # Training edge embeddings
    # --------------------------------------------------------

    selected_drug_embeddings = drug_embeddings[
        train_drug_ids
    ]

    selected_microbe_embeddings = microbe_embeddings[
        train_microbe_ids
    ]

    # --------------------------------------------------------
    # Decoder
    # --------------------------------------------------------

    logits = decoder(
        selected_drug_embeddings,
        selected_microbe_embeddings,
    ).squeeze(-1)

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    loss = criterion(
        logits,
        train_labels,
    )

    # --------------------------------------------------------
    # Backprop
    # --------------------------------------------------------

    loss.backward()

    optimizer.step()

    train_loss = loss.item()

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    val_metrics = evaluate(
        model,
        decoder,
        graph,
        val_drug_ids,
        val_microbe_ids,
        val_labels,
    )

    print(
        f"Epoch {epoch:03d} | "
        f"Train Loss = {train_loss:.6f} | "
        f"Val ROC-AUC = {val_metrics['roc_auc']:.4f} | "
        f"Val PR-AUC = {val_metrics['pr_auc']:.4f} | "
        f"Val F1 = {val_metrics['f1']:.4f}"
    )

    # --------------------------------------------------------
    # Select checkpoint using validation PR-AUC
    # --------------------------------------------------------

    if val_metrics["pr_auc"] > best_val_pr_auc:

        best_val_pr_auc = val_metrics["pr_auc"]

        best_checkpoint = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_roc_auc": val_metrics["roc_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_f1": val_metrics["f1"],
            "hagat_state_dict": model.state_dict(),
            "decoder_state_dict": decoder.state_dict(),
        }

        torch.save(
            best_checkpoint,
            MODEL_PATH,
        )

        print(
            f"  ✓ Best checkpoint saved "
            f"(Val PR-AUC = {best_val_pr_auc:.4f})"
        )


# ============================================================
# Training completed
# ============================================================

print("\n" + "=" * 70)
print("Training Completed")
print("=" * 70)

print(
    f"Best Validation PR-AUC : "
    f"{best_val_pr_auc:.4f}"
)

print(
    f"Best Model              : "
    f"{MODEL_PATH}"
)


# ============================================================
# Load BEST checkpoint
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
)

model.load_state_dict(
    checkpoint["hagat_state_dict"]
)

decoder.load_state_dict(
    checkpoint["decoder_state_dict"]
)


# ============================================================
# Final validation evaluation
# ============================================================

val_metrics = evaluate(
    model,
    decoder,
    graph,
    val_drug_ids,
    val_microbe_ids,
    val_labels,
)

best_threshold, val_best_f1 = find_best_threshold(
    val_metrics["labels"],
    val_metrics["probabilities"],
)


print("\n" + "=" * 70)
print("Validation Results")
print("=" * 70)

print(
    f"ROC-AUC     : {val_metrics['roc_auc']:.4f}"
)

print(
    f"PR-AUC      : {val_metrics['pr_auc']:.4f}"
)

print(
    f"F1 @ 0.50   : {val_metrics['f1']:.4f}"
)

print(
    f"Best F1     : {val_best_f1:.4f}"
)

print(
    f"Best Threshold (from validation) : "
    f"{best_threshold:.2f}"
)


# ============================================================
# FINAL TEST
# IMPORTANT:
# Test is evaluated only AFTER checkpoint selection.
# ============================================================

test_metrics = evaluate(
    model,
    decoder,
    graph,
    test_drug_ids,
    test_microbe_ids,
    test_labels,
)


# F1 using validation-selected threshold
test_pred_optimal = (
    test_metrics["probabilities"] >= best_threshold
).astype(int)

test_accuracy_optimal = accuracy_score(
    test_metrics["labels"],
    test_pred_optimal,
)

test_precision_optimal = precision_score(
    test_metrics["labels"],
    test_pred_optimal,
    zero_division=0,
)

test_recall_optimal = recall_score(
    test_metrics["labels"],
    test_pred_optimal,
    zero_division=0,
)

test_f1_optimal = f1_score(
    test_metrics["labels"],
    test_pred_optimal,
    zero_division=0,
)


# ============================================================
# Final test report
# ============================================================

print("\n" + "=" * 70)
print("FINAL LOCKED TEST RESULTS")
print("=" * 70)

print(
    f"ROC-AUC        : "
    f"{test_metrics['roc_auc']:.4f}"
)

print(
    f"PR-AUC         : "
    f"{test_metrics['pr_auc']:.4f}"
)

print(
    f"Accuracy       : "
    f"{test_metrics['accuracy']:.4f}"
)

print(
    f"Precision      : "
    f"{test_metrics['precision']:.4f}"
)

print(
    f"Recall         : "
    f"{test_metrics['recall']:.4f}"
)

print(
    f"F1 @ 0.50      : "
    f"{test_metrics['f1']:.4f}"
)

print(
    f"Accuracy @ Val Threshold  : "
    f"{test_accuracy_optimal:.4f}"
)

print(
    f"Precision @ Val Threshold : "
    f"{test_precision_optimal:.4f}"
)

print(
    f"Recall @ Val Threshold    : "
    f"{test_recall_optimal:.4f}"
)

print(
    f"F1 @ Val Threshold        : "
    f"{test_f1_optimal:.4f}"
)

print(
    f"Threshold selected on Val : "
    f"{best_threshold:.2f}"
)

print("=" * 70)


# ============================================================
# Save final metrics
# ============================================================

results = pd.DataFrame(
    [
        {
            "model": "HaGAT",
            "best_epoch": checkpoint["epoch"],

            "val_roc_auc": val_metrics["roc_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_f1_0_5": val_metrics["f1"],
            "val_best_threshold": best_threshold,
            "val_best_f1": val_best_f1,

            "test_roc_auc": test_metrics["roc_auc"],
            "test_pr_auc": test_metrics["pr_auc"],
            "test_accuracy_0_5": test_metrics["accuracy"],
            "test_precision_0_5": test_metrics["precision"],
            "test_recall_0_5": test_metrics["recall"],
            "test_f1_0_5": test_metrics["f1"],

            "test_accuracy_val_threshold": test_accuracy_optimal,
            "test_precision_val_threshold": test_precision_optimal,
            "test_recall_val_threshold": test_recall_optimal,
            "test_f1_val_threshold": test_f1_optimal,

            "num_drugs": NUM_DRUGS,
            "num_microbes": NUM_MICROBES,
            "train_samples": len(train_labels),
            "val_samples": len(val_labels),
            "test_samples": len(test_labels),
        }
    ]
)

results.to_csv(
    RESULT_PATH,
    index=False,
)


print(
    f"\nFinal metrics saved to: {RESULT_PATH}"
)

print(
    f"Best model saved to: {MODEL_PATH}"
)

print("=" * 70)
