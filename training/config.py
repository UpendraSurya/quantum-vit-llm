"""
Central configuration for training.

Edit this file to change hyperparameters, paths, or device settings.
All other modules import from here so changes propagate everywhere.
"""

import torch

# ---- Hardware ----
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Dataset ----
# Kaggle path:   /kaggle/input/datasets/raddar/chest-xrays-indiana-university
# Local path:    update to wherever you stored the dataset
DATA_DIR    = "/kaggle/input/datasets/raddar/chest-xrays-indiana-university"
BATCH_SIZE  = 8
NUM_WORKERS = 4

# ---- Training ----
EPOCHS      = 6
LR          = 1e-5
RANDOM_SEED = 42

# ---- Output ----
RESULTS_DIR = "results"
