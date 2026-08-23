from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms


# Paths

PART3_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PART3_ROOT.parent

MODEL_PATH = (PROJECT_ROOT / "models" / "product_classifier.pt")

SAMPLE_IMAGE = (PROJECT_ROOT / "data" / "sample_images" / "00000_Ankle_boot.png")

# Config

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

# Independent preprocessing

def build_transform():
    return transforms.Compose(
        [
            transforms.Grayscale(
                num_output_channels=3
            ),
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


# Independent model verification

def verify_saved_model():

    print("PART 3 — PART 2 MODEL ARTIFACT VERIFICATION")
    print("-" * 60)

    print("\nModel:")
    print(MODEL_PATH)

    print("\nImage:")
    print(SAMPLE_IMAGE)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Saved Part 2 model not found: {MODEL_PATH}"
        )

    if not SAMPLE_IMAGE.exists():
        raise FileNotFoundError(
            f"Sample image not found: {SAMPLE_IMAGE}"
        )

    # Recreate the Part 2 model architecture independently.

    model = models.resnet18(weights=None)

    model.fc = torch.nn.Linear(
        model.fc.in_features,
        len(CLASS_NAMES),
    )

    state_dict = torch.load(MODEL_PATH, map_location="cpu")

    model.load_state_dict(state_dict)

    model.eval()

    # Load and preprocess the real committed image.

    image = Image.open(SAMPLE_IMAGE)

    transform = build_transform()

    image_tensor = transform(image).unsqueeze(0)

    # Direct prediction.

    with torch.no_grad():

        logits = model(image_tensor)

        probabilities = torch.softmax(logits, dim=1)

        confidence, predicted_class = (probabilities.max(dim=1))

    class_index = int(predicted_class.item())

    category = CLASS_NAMES[class_index]

    confidence_value = float(confidence.item())

    # Output.

    print("\nIndependent prediction:")
    print(f"Category:   {category}")

    print(f"Confidence: {confidence_value:.4f}")

    print("\nVerification result:")
    print("Saved Part 2 model loaded successfully.")
    print("Real committed sample image processed successfully.")
    print("Direct model inference completed successfully.")

    print("\nArtifact verification PASSED.")


if __name__ == "__main__":
    verify_saved_model()