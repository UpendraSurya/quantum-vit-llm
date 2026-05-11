"""
GradCAM visualisation for the ViT backbone inside QuantumModel or ClassicalModel.

ViT outputs sequence tokens, not 2D feature maps, so we need a reshape transform
to convert (B, 196, dim) token sequences into (B, dim, 14, 14) spatial maps
before GradCAM can produce heatmaps.

Usage
-----
    from explainability.gradcam import run_gradcam

    run_gradcam(quantum_model, test_loader, device, num_samples=6,
                save_path="results/gradcam.png")
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


def reshape_transform(tensor, height: int = 14, width: int = 14):
    """
    Convert ViT token output to CNN-style (B, C, H, W) for GradCAM.

    Removes the CLS token (index 0), reshapes the remaining 196 patch tokens
    into a 14x14 spatial grid, and permutes to (B, C, H, W).
    """
    tensor = tensor[:, 1:, :]                                      # drop CLS
    result = tensor.reshape(tensor.size(0), height, width, tensor.size(2))
    return result.permute(0, 3, 1, 2)


class VisionWrapper(nn.Module):
    """
    Wraps the full multimodal model so GradCAM only sees the image input.

    Text inputs (ids, mask) are fixed from the current batch and held constant.
    """

    def __init__(self, model, input_ids, attention_mask):
        super().__init__()
        self.model = model
        self.input_ids      = input_ids
        self.attention_mask = attention_mask

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        b    = imgs.shape[0]
        ids  = self.input_ids[:b]
        mask = self.attention_mask[:b]
        return self.model(imgs, ids, mask)


def run_gradcam(
    model: nn.Module,
    test_loader,
    device,
    num_samples: int = 6,
    save_path: str = "results/gradcam.png",
    target_class: int = 1,
):
    """
    Generate and save a GradCAM visualisation grid.

    Each row shows: original X-ray | raw heatmap | overlay.

    Args:
        model        : trained QuantumModel or ClassicalModel
        test_loader  : DataLoader for test set
        device       : torch device
        num_samples  : how many images to visualise
        save_path    : where to save the output PNG
        target_class : class index to explain (1 = Abnormal)
    """
    model.eval()
    model.to(device)

    imgs, ids, mask, labels = next(iter(test_loader))
    imgs = imgs[:num_samples].to(device)
    ids  = ids.to(device)
    mask = mask.to(device)

    wrapped = VisionWrapper(model, ids, mask).to(device)
    cam     = GradCAM(
        model=wrapped,
        target_layers=[wrapped.model.vit.blocks[-1].norm1],
        reshape_transform=reshape_transform,
    )

    targets        = [ClassifierOutputTarget(target_class)] * num_samples
    grayscale_cams = cam(input_tensor=imgs, targets=targets)

    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 3 * num_samples))

    for i in range(num_samples):
        img_np = imgs[i].detach().cpu().permute(1, 2, 0).numpy()
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())

        heatmap = grayscale_cams[i]
        overlay = show_cam_on_image(img_np.astype("float32"), heatmap, use_rgb=True)

        axes[i, 0].imshow(img_np)
        axes[i, 0].set_title("Original X-ray")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(heatmap, cmap="jet")
        axes[i, 1].set_title("GradCAM Heatmap")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title("Overlay")
        axes[i, 2].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"GradCAM saved to {save_path}")
