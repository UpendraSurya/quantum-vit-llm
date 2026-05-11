"""
Entry point — train both models and produce all evaluation outputs.

Usage
-----
    # On Kaggle (GPU)
    python run.py

    # Override dataset path
    python run.py --data-dir /path/to/dataset

    # Train quantum model only
    python run.py --model quantum

    # Train classical model only
    python run.py --model classical
"""

import os
import argparse
import torch

from dataset    import load_data
from models     import QuantumModel, ClassicalModel
from training   import run_benchmark, DEVICE, DATA_DIR, BATCH_SIZE, EPOCHS
from explainability import run_gradcam, run_shap
from utils      import plot_confusion_matrix, plot_roc_curve
from transformers import DistilBertTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="Quantum-ViT-LLM training pipeline")
    parser.add_argument("--data-dir", default=DATA_DIR,
                        help="Path to IU X-Ray dataset root")
    parser.add_argument("--model", choices=["quantum", "classical", "both"],
                        default="both", help="Which model(s) to train")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--skip-explainability", action="store_true",
                        help="Skip GradCAM and SHAP (saves time)")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs("results", exist_ok=True)

    print(f"Device : {DEVICE}")
    print(f"Dataset: {args.data_dir}")
    print()

    train_loader, test_loader, _, _ = load_data(
        args.data_dir, batch_size=args.batch_size
    )

    # Select models to run
    models = {}
    if args.model in ("quantum", "both"):
        models["Quantum-ViT-LLM"]    = QuantumModel()
    if args.model in ("classical", "both"):
        models["Classical-ViT-LLM"]  = ClassicalModel()

    # Train + evaluate
    results_df = run_benchmark(models, train_loader, test_loader, DEVICE)
    print(results_df)

    if args.skip_explainability:
        return

    # Explainability for the first model in the dict
    primary_name, primary_model = next(iter(models.items()))
    print(f"\nRunning explainability for: {primary_name}")

    run_gradcam(primary_model, test_loader, DEVICE,
                save_path="results/gradcam.png")

    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    run_shap(primary_model, test_loader, tokenizer, DEVICE,
             save_html="results/shap_text.html")


if __name__ == "__main__":
    main()
