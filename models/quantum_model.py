"""
Quantum-ViT-LLM: hybrid quantum-classical model for multimodal medical image diagnosis.

Architecture
------------
Image branch  : ViT-Small/16 (pretrained) -> QuantumFeatureEncoder
Text branch   : DistilBERT [CLS] token
Fusion        : projected concatenation -> QuantumCrossAttention + QuantumGatedFusion
                -> QuantumFusion -> QuantumPositionalEncoding -> QuantumAttention
Classifier    : Linear(256, 2)

Total parameters: ~88.4M
"""

import torch
import torch.nn as nn
import timm
import pennylane as qml
from transformers import DistilBertModel

from .quantum_circuits import (
    attention_circuit, encoder_circuit, fusion_circuit,
    cross_circuit, gate_circuit, positional_circuit,
    WEIGHT_SHAPE, N_QUBITS,
)


# ---------------------------------------------------------------------------
# Quantum module building blocks
# ---------------------------------------------------------------------------

class QuantumFeatureEncoder(nn.Module):
    """Compress ViT features into qubit space, apply quantum circuit, expand back."""

    def __init__(self, dim: int):
        super().__init__()
        self.reduce  = nn.Linear(dim, N_QUBITS)
        self.q_layer = qml.qnn.TorchLayer(encoder_circuit, WEIGHT_SHAPE)
        self.expand  = nn.Linear(N_QUBITS, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reduced = torch.tanh(self.reduce(x))
        device  = reduced.device
        q_out   = self.q_layer(reduced.to("cpu"))
        return self.expand(q_out.to(device))


class QuantumFusion(nn.Module):
    """Apply a variational quantum circuit to the fused multimodal representation."""

    def __init__(self, dim: int):
        super().__init__()
        self.reduce  = nn.Linear(dim, N_QUBITS)
        self.q_layer = qml.qnn.TorchLayer(fusion_circuit, WEIGHT_SHAPE)
        self.expand  = nn.Linear(N_QUBITS, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reduced = torch.tanh(self.reduce(x))
        device  = reduced.device
        q_out   = self.q_layer(reduced.to("cpu"))
        return self.expand(q_out.to(device))


class QuantumAttention(nn.Module):
    """
    Quantum self-attention layer.

    Projects Q and K into qubit space, computes PauliZ expectation scores,
    then uses them as multiplicative attention weights on V.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.q_proj   = nn.Linear(dim, N_QUBITS)
        self.k_proj   = nn.Linear(dim, N_QUBITS)
        self.v_proj   = nn.Linear(dim, dim)
        self.q_layer  = qml.qnn.TorchLayer(attention_circuit, WEIGHT_SHAPE)
        self.out_proj = nn.Linear(N_QUBITS, dim)
        self.softmax  = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Q      = torch.tanh(self.q_proj(x))
        K      = torch.tanh(self.k_proj(x))
        V      = self.v_proj(x)
        sim    = Q * K
        device = sim.device
        scores = self.q_layer(sim.to("cpu")).to(device)
        scores = self.softmax(self.out_proj(scores))
        return V * scores


class QuantumCrossAttention(nn.Module):
    """
    Cross-modal quantum attention between image and text features.

    Computes element-wise interaction in qubit space, producing a weight
    vector that blends the two modalities.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.img_proj = nn.Linear(dim, N_QUBITS)
        self.txt_proj = nn.Linear(dim, N_QUBITS)
        self.q_layer  = qml.qnn.TorchLayer(cross_circuit, WEIGHT_SHAPE)
        self.expand   = nn.Linear(N_QUBITS, dim)
        self.softmax  = nn.Softmax(dim=-1)

    def forward(self, img_feat: torch.Tensor, txt_feat: torch.Tensor) -> torch.Tensor:
        img_q       = torch.tanh(self.img_proj(img_feat))
        txt_q       = torch.tanh(self.txt_proj(txt_feat))
        interaction = img_q * txt_q
        device      = interaction.device
        q_out       = self.q_layer(interaction.to("cpu")).to(device)
        weights     = self.softmax(self.expand(q_out))
        return img_feat * weights + txt_feat * weights


class QuantumGatedFusion(nn.Module):
    """
    Quantum-learned sigmoid gate that blends image and text features.

    gate = sigmoid(quantum_circuit(img + txt))
    output = gate * img + (1 - gate) * txt
    """

    def __init__(self, dim: int):
        super().__init__()
        self.img_proj = nn.Linear(dim, N_QUBITS)
        self.txt_proj = nn.Linear(dim, N_QUBITS)
        self.q_layer  = qml.qnn.TorchLayer(gate_circuit, WEIGHT_SHAPE)
        self.expand   = nn.Linear(N_QUBITS, dim)
        self.sigmoid  = nn.Sigmoid()

    def forward(self, img_feat: torch.Tensor, txt_feat: torch.Tensor) -> torch.Tensor:
        img_q   = torch.tanh(self.img_proj(img_feat))
        txt_q   = torch.tanh(self.txt_proj(txt_feat))
        inp     = img_q + txt_q
        device  = inp.device
        q_out   = self.q_layer(inp.to("cpu")).to(device)
        gate    = self.sigmoid(self.expand(q_out))
        return gate * img_feat + (1 - gate) * txt_feat


class QuantumPositionalEncoding(nn.Module):
    """Add a quantum-computed positional bias to the fused representation."""

    def __init__(self, dim: int):
        super().__init__()
        self.reduce  = nn.Linear(dim, N_QUBITS)
        self.q_layer = qml.qnn.TorchLayer(positional_circuit, WEIGHT_SHAPE)
        self.expand  = nn.Linear(N_QUBITS, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q    = torch.tanh(self.reduce(x))
        device = x_q.device
        q_out  = self.q_layer(x_q.to("cpu")).to(device)
        return x + self.expand(q_out)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class QuantumModel(nn.Module):
    """
    Full Quantum-ViT-LLM model.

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

        self.q_encoder = QuantumFeatureEncoder(vit_dim)
        self.proj      = nn.Linear(vit_dim + text_dim, 256)
        self.q_cross   = QuantumCrossAttention(256)
        self.q_gate    = QuantumGatedFusion(256)
        self.qfusion   = QuantumFusion(256)
        self.qpos      = QuantumPositionalEncoding(256)
        self.qattn     = QuantumAttention(256)
        self.classifier = nn.Linear(256, num_classes)

    def forward(
        self,
        imgs: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        # --- Image branch ---
        img_feat = self.vit(imgs)
        img_feat = self.q_encoder(img_feat)

        # --- Text branch ---
        text_feat = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state[:, 0, :]  # [CLS] token

        # --- Separate projections into 256-dim space ---
        img_proj = self.proj(torch.cat([img_feat, torch.zeros_like(text_feat)], dim=1))
        txt_proj = self.proj(torch.cat([torch.zeros_like(img_feat), text_feat], dim=1))

        # --- Cross-modal fusion ---
        cross = self.q_cross(img_proj, txt_proj)
        gated = self.q_gate(img_proj, txt_proj)
        fused = cross + gated

        # --- Quantum refinement ---
        fused    = self.qfusion(fused)
        fused    = self.qpos(fused)
        attn_out = self.qattn(fused)

        return self.classifier(attn_out)
