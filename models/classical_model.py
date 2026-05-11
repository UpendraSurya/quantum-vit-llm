"""
Classical-ViT-LLM: structurally identical baseline for fair comparison against QuantumModel.

Every quantum module is replaced by a classical equivalent of similar parameter count:
  QuantumFeatureEncoder    -> ClassicalFeatureEncoder  (2-layer MLP)
  QuantumFusion            -> ClassicalFusion          (2-layer MLP)
  QuantumCrossAttention    -> ClassicalCrossAttention  (MultiheadAttention)
  QuantumGatedFusion       -> ClassicalGatedFusion     (learned sigmoid gate)
  QuantumAttention         -> ClassicalAttention       (MultiheadAttention)
  QuantumPositionalEncoding -> (absorbed into ClassicalFusion)

ViT backbone, text backbone, projection layer, and classifier are identical.
"""

import torch
import torch.nn as nn
import timm
from transformers import DistilBertModel


# ---------------------------------------------------------------------------
# Classical module building blocks (drop-in replacements for quantum modules)
# ---------------------------------------------------------------------------

class ClassicalFeatureEncoder(nn.Module):
    """Two-layer MLP with residual — replaces QuantumFeatureEncoder."""

    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ClassicalFusion(nn.Module):
    """Two-layer MLP — replaces QuantumFusion."""

    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ClassicalCrossAttention(nn.Module):
    """
    Standard multi-head cross-attention — replaces QuantumCrossAttention.

    Queries from image, keys/values from text.
    """

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

    def forward(self, img_feat: torch.Tensor, txt_feat: torch.Tensor) -> torch.Tensor:
        img_feat = img_feat.unsqueeze(1)
        txt_feat = txt_feat.unsqueeze(1)
        out, _   = self.attn(img_feat, txt_feat, txt_feat)
        return out.squeeze(1)


class ClassicalGatedFusion(nn.Module):
    """
    Learned sigmoid gate — replaces QuantumGatedFusion.

    gate = sigmoid(W * [img; txt])
    output = gate * img + (1 - gate) * txt
    """

    def __init__(self, dim: int):
        super().__init__()
        self.fc = nn.Linear(dim * 2, dim)

    def forward(self, img_feat: torch.Tensor, txt_feat: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.fc(torch.cat([img_feat, txt_feat], dim=1)))
        return gate * img_feat + (1 - gate) * txt_feat


class ClassicalAttention(nn.Module):
    """Standard multi-head self-attention — replaces QuantumAttention."""

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        out, _ = self.attn(x, x, x)
        return out.squeeze(1)


# ---------------------------------------------------------------------------
# Full classical model
# ---------------------------------------------------------------------------

class ClassicalModel(nn.Module):
    """
    Classical-ViT-LLM baseline model.

    Identical structure to QuantumModel — same backbones, same projection
    dimension, same classifier — but every quantum circuit is replaced by a
    classical module of similar complexity.

    Args:
        num_classes: number of output classes (default 2: Normal / Abnormal)
    """

    def __init__(self, num_classes: int = 2):
        super().__init__()

        self.vit = timm.create_model(
            "vit_small_patch16_224",
            pretrained=True,
            num_classes=0,
        )
        self.text_model = DistilBertModel.from_pretrained("distilbert-base-uncased")

        vit_dim  = self.vit.num_features   # 384 for ViT-Small
        text_dim = 768                     # DistilBERT hidden size

        self.encoder    = ClassicalFeatureEncoder(vit_dim)
        self.proj       = nn.Linear(vit_dim + text_dim, 256)
        self.cross      = ClassicalCrossAttention(256)
        self.gate       = ClassicalGatedFusion(256)
        self.fusion     = ClassicalFusion(256)
        self.attn       = ClassicalAttention(256)
        self.classifier = nn.Linear(256, num_classes)

    def forward(
        self,
        imgs: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        # --- Image branch ---
        img_feat = self.vit(imgs)
        img_feat = self.encoder(img_feat)

        # --- Text branch ---
        text_feat = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state[:, 0, :]  # [CLS] token

        # --- Separate projections into 256-dim space ---
        img_proj = self.proj(torch.cat([img_feat, torch.zeros_like(text_feat)], dim=1))
        txt_proj = self.proj(torch.cat([torch.zeros_like(img_feat), text_feat], dim=1))

        # --- Cross-modal fusion ---
        cross = self.cross(img_proj, txt_proj)
        gated = self.gate(img_proj, txt_proj)
        fused = cross + gated

        # --- Classical refinement ---
        fused    = self.fusion(fused)
        attn_out = self.attn(fused)

        return self.classifier(attn_out)
