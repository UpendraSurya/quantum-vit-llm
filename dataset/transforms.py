"""Image preprocessing transforms for chest X-ray inputs."""

import torchvision.transforms as T


def get_transform():
    """
    Standard ImageNet-normalised transform for ViT-Small/16 input.

    Resize to 224x224, convert to tensor, normalise with ImageNet stats.
    """
    return T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225],
        ),
    ])
