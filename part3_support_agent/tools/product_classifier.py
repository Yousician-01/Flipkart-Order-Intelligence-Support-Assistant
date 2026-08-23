from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms

# Paths

PART3_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PART3_ROOT.parent

MODEL_PATH = (PROJECT_ROOT / "models" / "product_classifier.pt")

# Configuration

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

IMAGE_SIZE = 224

IMAGENET_MEAN = [0.485, 0.456, 0.406]

IMAGENET_STD = [0.229, 0.224, 0.225]

# Device

DEVICE = torch.device("cpu")

# Model

def build_model():
    """
    Recreate the Part 2 ResNet-18 architecture and load
    the saved classifier weights.
    """

    model = models.resnet18( weights=None)

    model.fc = torch.nn.Linear(
        model.fc.in_features,
        len(CLASS_NAMES),
    )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Product classifier not found: {MODEL_PATH}"
        )

    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    return model

# Preprocessing

def build_transform():
    """
    Reproduce the preprocessing used by the Part 2 classifier.

    Fashion-MNIST is grayscale, so the single channel is converted
    to RGB before resizing to the ResNet-18 input size.
    """

    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ]
    )


# Public tool

def classify_product_image(
    image_path: str,
) -> dict:
    """
    Classify a product image using Part 2's saved classifier.

    Parameters:

    image_path : str
        Path to an image file.

    Returns:
    
    dict
        {
            "category": str,
            "confidence": float
        }
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if not image_path.is_file():
        raise ValueError(
            f"Image path is not a file: {image_path}"
        )

    try:
        image = Image.open(image_path)
    except Exception as exc:
        raise ValueError(
            f"Unable to open image: {image_path}"
        ) from exc

    transform = build_transform()

    image_tensor = transform(image).unsqueeze(0)

    model = build_model()

    with torch.no_grad():

        logits = model(image_tensor.to(DEVICE))

        probabilities = torch.softmax(logits, dim=1)

        confidence, predicted_class = (probabilities.max(dim=1))

    class_index = int(predicted_class.item())

    return {
        "category": CLASS_NAMES[class_index],
        "confidence": float(
            confidence.item()
        ),
    }


# Manual verification

if __name__ == "__main__":

    SAMPLE_IMAGE = (PROJECT_ROOT / "data" / "sample_images" / "00000_Ankle_boot.png")

    print("PART 3 — PRODUCT IMAGE CLASSIFIER")
    print("-" * 60)

    print(f"\nModel:")
    print(MODEL_PATH)

    print(f"\nImage:")
    print(SAMPLE_IMAGE)

    result = classify_product_image(str(SAMPLE_IMAGE))

    print("\nPrediction:")
    print(f"Category:   {result['category']}")
    print(f"Confidence: {result['confidence']:.4f}")

    print("\nTool verification successful.")