"""
Training and evaluation loop shared by both QuantumModel and ClassicalModel.

Usage
-----
    from training.train import train_model, evaluate, run_benchmark

    model      = QuantumModel()
    train_time = train_model(model, train_loader, device, epochs=6)
    metrics    = evaluate(model, test_loader, device)
"""

import time
import torch
import torch.nn as nn
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_curve, auc,
)

from .config import DEVICE, EPOCHS, LR


def train_model(
    model: nn.Module,
    train_loader,
    device=DEVICE,
    epochs: int = EPOCHS,
    lr: float = LR,
) -> float:
    """
    Train a model for the given number of epochs.

    Args:
        model        : QuantumModel or ClassicalModel
        train_loader : DataLoader for training set
        device       : torch device
        epochs       : number of training epochs
        lr           : learning rate

    Returns:
        training time in minutes
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )

    start = time.time()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for batch_idx, (imgs, ids, mask, labels) in enumerate(train_loader):
            imgs, ids, mask, labels = (
                imgs.to(device), ids.to(device),
                mask.to(device), labels.to(device),
            )

            optimizer.zero_grad()
            outputs = model(imgs, ids, mask)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if batch_idx % 75 == 0:
                elapsed = (time.time() - start) / 60
                print(
                    f"  Epoch {epoch+1}/{epochs} | Batch {batch_idx:>4}/{len(train_loader)}"
                    f" | Loss: {loss.item():.4f} | Elapsed: {elapsed:.1f} min"
                )

        print(f"Epoch {epoch+1} complete — total loss: {running_loss:.3f}\n")

    return (time.time() - start) / 60


def evaluate(model: nn.Module, test_loader, device=DEVICE) -> dict:
    """
    Evaluate a trained model on the test set.

    Returns a dictionary with accuracy, precision, recall, F1, AUC,
    inference time, and raw predictions/labels for further analysis.
    """
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    start = time.time()

    with torch.no_grad():
        for imgs, ids, mask, labels in test_loader:
            imgs, ids, mask = imgs.to(device), ids.to(device), mask.to(device)
            outputs = model(imgs, ids, mask)
            probs   = torch.softmax(outputs, dim=1)[:, 1]
            preds   = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    infer_time = time.time() - start
    fpr, tpr, _ = roc_curve(all_labels, all_probs)

    metrics = {
        "accuracy"  : accuracy_score(all_labels, all_preds),
        "precision" : precision_score(all_labels, all_preds, zero_division=0),
        "recall"    : recall_score(all_labels, all_preds, zero_division=0),
        "f1"        : f1_score(all_labels, all_preds, zero_division=0),
        "auc"       : auc(fpr, tpr),
        "fpr"       : fpr,
        "tpr"       : tpr,
        "infer_time": infer_time,
        "labels"    : all_labels,
        "preds"     : all_preds,
        "probs"     : all_probs,
    }

    print("\n===== Evaluation Metrics =====")
    for k in ["accuracy", "precision", "recall", "f1", "auc"]:
        print(f"  {k:<12}: {metrics[k]:.4f}")
    print(f"  inference  : {infer_time:.1f}s")

    return metrics


def run_benchmark(models: dict, train_loader, test_loader, device=DEVICE) -> pd.DataFrame:
    """
    Train and evaluate multiple models, return a summary DataFrame.

    Args:
        models : dict of {name: model_instance}

    Returns:
        DataFrame with one row per model
    """
    rows = []

    for name, model in models.items():
        print(f"\n{'='*60}")
        print(f"  Training: {name}")
        print(f"{'='*60}")

        params     = sum(p.numel() for p in model.parameters())
        train_time = train_model(model, train_loader, device)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        metrics = evaluate(model, test_loader, device)

        mem = (
            torch.cuda.max_memory_allocated() / 1024 ** 3
            if torch.cuda.is_available() else 0
        )

        rows.append({
            "Model"       : name,
            "Accuracy"    : round(metrics["accuracy"], 4),
            "Precision"   : round(metrics["precision"], 4),
            "Recall"      : round(metrics["recall"], 4),
            "F1"          : round(metrics["f1"], 4),
            "AUC"         : round(metrics["auc"], 4),
            "Train (min)" : round(train_time, 2),
            "Infer (sec)" : round(metrics["infer_time"], 2),
            "GPU (GB)"    : round(mem, 2),
            "Parameters"  : params,
        })

    results_df = pd.DataFrame(rows)
    print("\n\n===== BENCHMARK SUMMARY =====")
    print(results_df.to_string(index=False))
    results_df.to_csv("results/benchmark_results.csv", index=False)

    return results_df
