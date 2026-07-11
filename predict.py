import torch
import torch.nn.functional as F

from utils.model_loader import load_model
from utils.image_utils import preprocess_image

CLASS_NAMES = [
    "MildDemented",
    "ModerateDemented",
    "NonDemented",
    "VeryMildDemented"
]

model = load_model()

def predict_image(image_file):

    # Preprocess image
    image = preprocess_image(image_file)

    # Same device as model
    device = next(model.parameters()).device

    image = image.to(device)

    with torch.no_grad():

        outputs = model(image)

        probabilities = F.softmax(outputs, dim=1)

        confidence, prediction = torch.max(probabilities, dim=1)

    predicted_class = CLASS_NAMES[prediction.item()]

    confidence = confidence.item() * 100

    probability_dict = {}

    for i, class_name in enumerate(CLASS_NAMES):

        probability_dict[class_name] = round(
            probabilities[0][i].item() * 100,
            2
        )

    return {
        "prediction": predicted_class,
        "confidence": round(confidence, 2),
        "probabilities": probability_dict
    }



