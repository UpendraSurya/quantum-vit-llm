"""
IU X-Ray dataset loader.

Dataset: Indiana University Chest X-Ray Collection
Source : https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university
Classes: 0 = Normal, 1 = Abnormal  (derived from the 'Problems' column)

Each sample returns:
  image tensor  : (3, 224, 224) — normalised chest X-ray
  input_ids     : (128,)        — DistilBERT token ids for the radiology report
  attention_mask: (128,)        — DistilBERT attention mask
  label         : scalar long   — 0 or 1
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
from transformers import DistilBertTokenizer

from .transforms import get_transform


TOKENIZER = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
MAX_LENGTH = 128


class XrayDataset(Dataset):
    """
    Multimodal dataset combining chest X-ray images and radiology text reports.

    Args:
        df      : DataFrame with columns [filename, findings, impression, label]
        img_dir : path to the folder containing image files
    """

    def __init__(self, df: pd.DataFrame, img_dir: str):
        self.df      = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = get_transform()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]

        # --- Image ---
        img_path = os.path.join(self.img_dir, row["filename"])
        img      = Image.open(img_path).convert("RGB")
        img      = self.transform(img)

        # --- Text (findings + impression concatenated) ---
        text = str(row["findings"]) + " " + str(row["impression"])
        tok  = TOKENIZER(
            text,
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        return (
            img,
            tok["input_ids"].squeeze(0),
            tok["attention_mask"].squeeze(0),
            torch.tensor(row["label"]).long(),
        )


def load_data(base_dir: str, batch_size: int = 8, num_workers: int = 4):
    """
    Load IU X-Ray CSVs, merge, create train/test split, return DataLoaders.

    Args:
        base_dir    : root directory of the Kaggle dataset
        batch_size  : samples per batch
        num_workers : DataLoader worker processes

    Returns:
        train_loader, test_loader, train_df, test_df
    """
    proj = pd.read_csv(os.path.join(base_dir, "indiana_projections.csv"))
    rep  = pd.read_csv(os.path.join(base_dir, "indiana_reports.csv"))
    df   = proj.merge(rep, on="uid")

    df["label"] = (df["Problems"] != "normal").astype(int)

    img_dir   = os.path.join(base_dir, "images", "images_normalized")
    train_df  = df.sample(frac=0.8, random_state=42)
    test_df   = df.drop(train_df.index)

    train_loader = DataLoader(
        XrayDataset(train_df, img_dir),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    test_loader = DataLoader(
        XrayDataset(test_df, img_dir),
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    print(f"Dataset loaded — total: {len(df)}, train: {len(train_df)}, test: {len(test_df)}")
    return train_loader, test_loader, train_df, test_df
