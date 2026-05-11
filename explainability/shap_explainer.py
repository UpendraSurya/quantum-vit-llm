"""
SHAP text explainability for the report (text) branch of QuantumModel / ClassicalModel.

Explains which words in a radiology report most influence the model's
prediction for the Abnormal class (class index 1).

Usage
-----
    from explainability.shap_explainer import run_shap

    run_shap(quantum_model, test_loader, tokenizer, device)
"""

import torch
import torch.nn as nn
import shap
from transformers import DistilBertTokenizer


class TextWrapper(nn.Module):
    """
    Wraps the multimodal model so SHAP only varies the text input.

    The image is fixed from the first test sample.  SHAP sends lists of
    raw strings, so this wrapper handles tokenisation internally.
    """

    def __init__(self, model: nn.Module, fixed_img: torch.Tensor, device, tokenizer):
        super().__init__()
        self.model      = model
        self.fixed_img  = fixed_img
        self.device     = device
        self.tokenizer  = tokenizer

    def forward(self, texts):
        enc = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        ids  = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        img  = self.fixed_img.repeat(ids.size(0), 1, 1, 1)

        with torch.no_grad():
            outputs = self.model(img, ids, mask)
            probs   = torch.softmax(outputs, dim=1)

        return probs[:, 1].cpu().numpy()   # probability of Abnormal class


def run_shap(
    model: nn.Module,
    test_loader,
    tokenizer: DistilBertTokenizer,
    device,
    save_html: str = "results/shap_text.html",
):
    """
    Compute SHAP values for one test sample and display token attributions.

    Args:
        model       : trained QuantumModel or ClassicalModel
        test_loader : DataLoader for test set
        tokenizer   : DistilBertTokenizer (must match training)
        device      : torch device
        save_html   : path to save the SHAP HTML visualisation
    """
    model.eval()
    model.to(device)

    imgs, ids, mask, labels = next(iter(test_loader))

    fixed_img   = imgs[0:1].to(device)
    text_sample = tokenizer.decode(ids[0], skip_special_tokens=True)

    wrapped  = TextWrapper(model, fixed_img, device, tokenizer)
    explainer = shap.Explainer(wrapped, shap.maskers.Text(tokenizer))

    print("Computing SHAP values (this may take a few minutes)...")
    shap_values = explainer([text_sample])

    shap.plots.text(shap_values[0])

    # Save HTML for sharing / paper appendix
    html = shap.plots.text(shap_values[0], display=False)
    with open(save_html, "w") as f:
        f.write(html)
    print(f"SHAP visualisation saved to {save_html}")

    return shap_values
