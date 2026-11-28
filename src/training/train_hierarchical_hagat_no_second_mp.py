import os
import sys
import random
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from src.data.create_training_data import create_training_dataset
from src.data.build_hagat_graph import build_hagat_graph
from src.models.hierarchical_hagat_no_second_mp import (
    HierarchicalHaGATNoSecondMPModel,
)
from src.models.edge_decoder import EdgeDecoder


SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42

MAX_EPOCHS = 400
PATIENCE = 60
HIDDEN_DIM = 128
OUTPUT_DIM = 64
HEADS = 4
DROPOUT = 0.2
LR = 0.001
WEIGHT_DECAY = 1e-5

TRAIN_PATH = os.environ.get("DM_TRAIN_PATH", "data/processed/train.csv")
VAL_PATH = os.environ.get("DM_VAL_PATH", "data/processed/val.csv")
TEST_PATH = os.environ.get("DM_TEST_PATH", "data/processed/test.csv")

RESULT_PATH = (
    f"results/hierarchical_hagat_no_second_mp_seed_{SEED}_metrics.csv"
)

MODEL_PATH = (
    f"saved_models/"
    f"best_hierarchical_hagat_no_second_mp_seed_{SEED}_model.pth"
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_scores(model, decoder, x_dict, edge_index_dict, df):
    model.eval()
    decoder.eval()

    with torch.no_grad():
        embeddings = model(
            x_dict,
            edge_index_dict,
        )

        drug_idx = torch.tensor(
            df["drug_id"].values,
            dtype=torch.long,
        )

        microbe_idx = torch.tensor(
            df["microbe_id"].values,
            dtype=torch.long,
        )

        logits = decoder(
            embeddings["drug"][drug_idx],
            embeddings["microbe"][microbe_idx],
        ).view(-1)

        probs = torch.sigmoid(logits).cpu().numpy()

    return probs


def evaluate(df, probs, threshold=0.5):
    y_true = df["label"].values.astype(int)
    y_pred = (probs >= threshold).astype(int)

    return {
        "roc_auc": roc_auc_score(y_true, probs),
        "pr_auc": average_precision_score(y_true, probs),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
    }


def find_best_threshold(df, probs):
    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in np.arange(0.05, 0.951, 0.01):
        metrics = evaluate(
            df,
            probs,
            threshold=float(threshold),
        )

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_threshold = float(threshold)

    return best_threshold, best_f1


def main():
    set_seed(SEED)

    print("=" * 70)
    print("HIERARCHICAL-HaGAT ABLATION")
    print("WITHOUT SECOND MESSAGE-PASSING STAGE")
    print("=" * 70)
    print(f"Seed: {SEED}")
    print()

    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)
    test_df = pd.read_csv(TEST_PATH)

    print("Dataset:")
    print(f"Train: {len(train_df)}")
    print(f"Val:   {len(val_df)}")
    print(f"Test:  {len(test_df)}")
    print()

    train_data = create_training_dataset(TRAIN_PATH, 1379, 175)

    graph = build_hagat_graph(
        TRAIN_PATH,
        num_drugs=1379,
        num_microbes=175,
    )

    x_dict = {
        key: value.clone()
        for key, value in graph.x_dict.items()
    }

    edge_index_dict = graph.edge_index_dict

    device = torch.device("cpu")

    x_dict = {
        key: value.to(device)
        for key, value in x_dict.items()
    }

    edge_index_dict = {
        key: value.to(device)
        for key, value in edge_index_dict.items()
    }

    model = HierarchicalHaGATNoSecondMPModel(
        drug_input_dim=1379,
        microbe_input_dim=175,
        hidden_dim=HIDDEN_DIM,
        output_dim=OUTPUT_DIM,
        heads=HEADS,
        dropout=DROPOUT,
    ).to(device)

    decoder = EdgeDecoder(
        embedding_dim=OUTPUT_DIM,
    ).to(device)

    model_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    decoder_params = sum(
        p.numel()
        for p in decoder.parameters()
        if p.requires_grad
    )

    total_params = model_params + decoder_params

    print(f"Model parameters:   {model_params}")
    print(f"Decoder parameters: {decoder_params}")
    print(f"Total trainable:    {total_params}")
    print()

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(decoder.parameters()),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    criterion = torch.nn.BCEWithLogitsLoss()

    train_drug_idx = torch.tensor(
        train_df["drug_id"].values,
        dtype=torch.long,
        device=device,
    )

    train_microbe_idx = torch.tensor(
        train_df["microbe_id"].values,
        dtype=torch.long,
        device=device,
    )

    train_labels = torch.tensor(
        train_df["label"].values,
        dtype=torch.float32,
        device=device,
    )

    best_val_pr = -1.0
    best_epoch = -1
    patience_counter = 0

    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        decoder.train()

        optimizer.zero_grad()

        embeddings = model(
            x_dict,
            edge_index_dict,
        )

        logits = decoder(
            embeddings["drug"][train_drug_idx],
            embeddings["microbe"][train_microbe_idx],
        ).view(-1)

        loss = criterion(
            logits,
            train_labels,
        )

        loss.backward()
        optimizer.step()

        val_probs = get_scores(
            model,
            decoder,
            x_dict,
            edge_index_dict,
            val_df,
        )

        val_metrics = evaluate(
            val_df,
            val_probs,
            threshold=0.5,
        )

        history.append(
            {
                "epoch": epoch,
                "loss": float(loss.item()),
                "val_roc_auc": val_metrics["roc_auc"],
                "val_pr_auc": val_metrics["pr_auc"],
                "val_f1": val_metrics["f1"],
            }
        )

        if epoch == 1 or val_metrics["pr_auc"] > best_val_pr:
            best_val_pr = val_metrics["pr_auc"]
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "decoder_state_dict": decoder.state_dict(),
                    "seed": SEED,
                    "epoch": epoch,
                },
                MODEL_PATH,
            )

        else:
            patience_counter += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d} | "
                f"Loss {loss.item():.4f} | "
                f"Val ROC {val_metrics['roc_auc']:.4f} | "
                f"Val PR {val_metrics['pr_auc']:.4f} | "
                f"Val F1 {val_metrics['f1']:.4f}"
            )

        if patience_counter >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    print()
    print("=" * 70)
    print("LOCKED TEST EVALUATION")
    print("=" * 70)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    decoder.load_state_dict(
        checkpoint["decoder_state_dict"]
    )

    val_probs = get_scores(
        model,
        decoder,
        x_dict,
        edge_index_dict,
        val_df,
    )

    best_threshold, best_val_f1 = find_best_threshold(
        val_df,
        val_probs,
    )

    test_probs = get_scores(
        model,
        decoder,
        x_dict,
        edge_index_dict,
        test_df,
    )

    test_metrics_05 = evaluate(
        test_df,
        test_probs,
        threshold=0.5,
    )

    test_metrics_val = evaluate(
        test_df,
        test_probs,
        threshold=best_threshold,
    )

    print(f"Best epoch: {best_epoch}")
    print(f"Best validation PR-AUC: {best_val_pr:.4f}")
    print(f"Validation-selected threshold: {best_threshold:.2f}")
    print(f"Validation F1 at threshold: {best_val_f1:.4f}")
    print()

    print(f"Test ROC-AUC:    {test_metrics_05['roc_auc']:.4f}")
    print(f"Test PR-AUC:     {test_metrics_05['pr_auc']:.4f}")
    print(f"Test Accuracy:   {test_metrics_05['accuracy']:.4f}")
    print(f"Test Precision:  {test_metrics_05['precision']:.4f}")
    print(f"Test Recall:     {test_metrics_05['recall']:.4f}")
    print(f"Test F1 @ 0.50:  {test_metrics_05['f1']:.4f}")
    print(
        f"Test F1 @ Val:   "
        f"{test_metrics_val['f1']:.4f}"
    )

    result_row = {
        "seed": SEED,
        "best_epoch": best_epoch,
        "val_pr_auc": best_val_pr,
        "val_selected_threshold": best_threshold,
        "test_roc_auc": test_metrics_05["roc_auc"],
        "test_pr_auc": test_metrics_05["pr_auc"],
        "test_accuracy": test_metrics_05["accuracy"],
        "test_precision": test_metrics_05["precision"],
        "test_recall": test_metrics_05["recall"],
        "test_f1_0.50": test_metrics_05["f1"],
        "test_f1_val_threshold": test_metrics_val["f1"],
        "trainable_parameters_model": model_params,
        "trainable_parameters_total": total_params,
    }

    pd.DataFrame([result_row]).to_csv(
        RESULT_PATH,
        index=False,
    )

    pd.DataFrame(history).to_csv(
        RESULT_PATH.replace(
            "_metrics.csv",
            "_history.csv",
        ),
        index=False,
    )

    print()
    print(f"Metrics saved: {RESULT_PATH}")
    print(
        "History saved: "
        f"{RESULT_PATH.replace('_metrics.csv', '_history.csv')}"
    )
    print(f"Model saved:   {MODEL_PATH}")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    os.makedirs("saved_models", exist_ok=True)
    main()
