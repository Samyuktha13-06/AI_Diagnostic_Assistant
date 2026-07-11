import torch
import torch.nn as nn

from torchvision.models import (
    convnext_tiny,
    ConvNeXt_Tiny_Weights
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

NUM_CLASSES = 4
def load_model():

    # Create ConvNeXt-Tiny architecture
    model = convnext_tiny(weights=None)

    # Replace the classifier
    model.classifier[2] = nn.Linear(
        model.classifier[2].in_features,
        NUM_CLASSES
    )

    # Load trained weights
    model.load_state_dict(
        torch.load(
            "models/best_convnext_tiny.pth",
            map_location=device
        )
    )

    # Move model to CPU/GPU
    model = model.to(device)

    # Evaluation mode
    model.eval()

    return model

