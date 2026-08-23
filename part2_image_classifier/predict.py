from pathlib import Path

import torch
from PIL import Image

from data import get_eval_transform
from model import build_model

# Config

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "product_classifier.pt"
DATA_PATH = PROJECT_ROOT / "data"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Fashion-MNIST class names.
CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

# Model loading

def load_model():
    """
    Load the trained product classifier from disk.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {MODEL_PATH}"
        )

    model = build_model()

    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)

    model.load_state_dict(state_dict)

    model = model.to(DEVICE)
    model.eval()

    return model

# Single-image prediction

def predict_image(image_path: str) -> dict:
    """
    Classify a single product image.

    Args:
        image_path: Path to a PNG/JPEG product image.

    Returns:
        Dictionary containing:
            predicted_class
            confidence
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    # Fashion-MNIST images are grayscale.
    # Convert explicitly to grayscale so the inference
    # pipeline matches the training data.
    image = Image.open(image_path).convert("L")

    transform = get_eval_transform()

    tensor = transform(image)

    # Add batch dimension.
    tensor = tensor.unsqueeze(0).to(DEVICE)

    model = load_model()

    with torch.no_grad():
        logits = model(tensor)

        probabilities = torch.softmax(logits, dim=1)

        confidence, predicted_index = (probabilities.max(dim=1))

    predicted_index = predicted_index.item()
    confidence = confidence.item()

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": confidence,
    }

# Main

def main():

    print("PART 2 - SINGLE IMAGE PREDICTION")
    print("-" * 50)

    # Temporary test image.
    # We will replace this with one of our exported
    # test-set PNGs once we create them.
    sample_image = Path(DATA_PATH / "sample_images" / "00000_Ankle_boot.png")

    result = predict_image(
        str(sample_image)
    )

    print(f"\nImage      : {sample_image}")
    print(
        f"Prediction : "
        f"{result['predicted_class']}"
    )
    print(
        f"Confidence : "
        f"{result['confidence']:.4f}"
    )


if __name__ == "__main__":
    main()