from PIL import Image
import torch
import os
import sys


sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing import test_transform

def preprocess_image(image_file):

    # Open image
    image = Image.open(image_file)

    # Convert to RGB
    image = image.convert("RGB")

    # Apply preprocessing
    image = test_transform(image)

    # Add batch dimension
    image = image.unsqueeze(0)

    return image
