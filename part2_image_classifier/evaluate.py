from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from data import (
    FASHION_MNIST_DIR,
    get_eval_transform,
    load_fashion_mnist,
)
from model import build_model


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "product_classifier.pt"
OUTPUT_DIR = PROJECT_ROOT / "part2_image_classifier" / "outputs"

BATCH_SIZE = 64

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Model loading

def load_trained_model():
    """
    Reconstruct the ResNet-18 architecture and load the
    trained feature-extraction classifier weights.
    """

    model = build_model()

    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)

    model.load_state_dict(state_dict)

    model = model.to(DEVICE)
    model.eval()

    return model

# Dataset

def create_test_loader():
    """
    Create the untouched Fashion-MNIST test DataLoader.

    Only deterministic evaluation transforms are applied.
    """

    test_dataset = torch.utils.data.Subset(
        # The dataset itself is loaded with the evaluation transform.
        # No training augmentation is applied.
        __import__("torchvision").datasets.FashionMNIST(
            root=FASHION_MNIST_DIR,
            train=False,
            transform=get_eval_transform(),
            download=False,
        ),
        range(10_000),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    return test_loader


# Prediction

@torch.no_grad()
def predict(model, test_loader):
    """
    Generate predictions for the complete test set.
    """

    model.eval()

    all_predictions = []
    all_labels = []

    for images, labels in test_loader:

        images = images.to(DEVICE)

        logits = model(images)

        predictions = logits.argmax(dim=1)

        all_predictions.append(predictions.cpu().numpy())

        all_labels.append(labels.numpy())

    predictions = np.concatenate(all_predictions)

    labels = np.concatenate(all_labels)

    return labels, predictions


# Evaluation metrics

def calculate_metrics(labels, predictions, class_names):
    """
    Calculate overall accuracy, confusion matrix,
    and per-class precision/recall.
    """

    accuracy = accuracy_score(labels, predictions)

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=np.arange(len(class_names)),
    )

    precision, recall, _, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            labels=np.arange(len(class_names)),
            zero_division=0,
        )
    )

    return (
        accuracy,
        matrix,
        precision,
        recall,
    )

# Reporting

def print_results(
    accuracy,
    matrix,
    precision,
    recall,
    class_names,
):
    """
    Print final test-set evaluation results.
    """

    print("PART 2 — FINAL TEST EVALUATION")
    print("-" * 50)

    print(f"\nTest Accuracy: {accuracy:.4f}")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    # Confusion matrix


    print("CONFUSION MATRIX")
    print("-" * 50)

    print("\nRows = Actual | Columns = Predicted\n")

    header = "Actual / Pred"
    print(f"{header:<16}" + "".join(f"{i:>6}" for i in range(len(class_names))))

    for index, row in enumerate(matrix):
        print(f"{index:<16}" + "".join(f"{value:>6}" for value in row))

    # Per-class metrics

    print("\nPER-CLASS PRECISION / RECALL")
    print("-" * 50)

    print(
        f"{'Class':<16}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
    )

    for index, class_name in enumerate(class_names):
        print(
            f"{class_name:<16}"
            f"{precision[index]:>12.4f}"
            f"{recall[index]:>12.4f}"
        )

# Save outputs


def save_results(
    accuracy,
    matrix,
    precision,
    recall,
    class_names,
):
    """
    Save evaluation results for later README documentation
    and analysis.
    """

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.savetxt(
        OUTPUT_DIR / "confusion_matrix.csv",
        matrix,
        delimiter=",",
        fmt="%d",
    )

    metrics_path = (OUTPUT_DIR / "per_class_metrics.csv")

    with open(metrics_path, "w", encoding="utf-8") as file:

        file.write(
            "class,precision,recall\n"
        )

        for index, class_name in enumerate(class_names):
            file.write(
                f"{class_name},"
                f"{precision[index]:.6f},"
                f"{recall[index]:.6f}\n"
            )

    summary_path = (OUTPUT_DIR / "evaluation_summary.txt")

    with open(summary_path, "w", encoding="utf-8") as file:

        file.write(f"Test Accuracy: {accuracy:.6f}\n")


# Main

def main():

    print("PART 2 - MODEL EVALUATION")
    print("-" * 50)

    print(f"\nDevice: {DEVICE}")

    # Verify model artifact

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")

    print(f"\nLoading model:")
    print(f"  {MODEL_PATH}")

    model = load_trained_model()

    print("Model loaded successfully.")

    # Load test dataset
    
    print("\nLoading untouched test set...")

    _, test_dataset = load_fashion_mnist()

    class_names = test_dataset.classes

    test_loader = create_test_loader()

    print(f"Test samples: {len(test_dataset):,}")

    # Generate predictions

    print("\nGenerating test predictions...")

    labels, predictions = predict(
        model,
        test_loader,
    )

    print("Test predictions complete.")

    # Calculate metrics
    (
        accuracy,
        matrix,
        precision,
        recall,
    ) = calculate_metrics(
        labels,
        predictions,
        class_names,
    )

    print_results(
        accuracy,
        matrix,
        precision,
        recall,
        class_names,
    )

    # Save results

    save_results(
        accuracy,
        matrix,
        precision,
        recall,
        class_names,
    )

    print("Evaluation artifacts saved to:")
    print(f"  {OUTPUT_DIR}")


if __name__ == "__main__":
    main()