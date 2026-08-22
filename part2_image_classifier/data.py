from pathlib import Path

import torch
from torchvision import datasets
from sklearn.model_selection import train_test_split

# Config

RANDOM_STATE = 42
VALIDATION_SIZE = 6_000

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
FASHION_MNIST_DIR = DATA_DIR / "fashion_mnist"

# load dataset

def load_fashion_mnist():
    """
    Download/load the standard Fashion-MNIST train and test splits.

    Returns:
        train_dataset: 60,000-image Fashion-MNIST training dataset
        test_dataset: 10,000-image Fashion-MNIST test dataset
    """

    train_dataset = datasets.FashionMNIST(
        root=FASHION_MNIST_DIR,
        train=True,
        download=True
    )

    test_dataset = datasets.FashionMNIST(
        root=FASHION_MNIST_DIR,
        train=False,
        download=True
    )

    return train_dataset, test_dataset

# Stratified train / validation split

def create_train_validation_split(train_dataset):
    """
    Create a stratified 54,000 / 6,000 split from the
    original 60,000-image training set.
    """

    indices = list(range(len(train_dataset)))
    labels = train_dataset.targets.numpy()

    train_indices, validation_indices = train_test_split(
        indices,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels
    )

    return train_indices, validation_indices

# Verification

def verify_split(train_dataset, test_dataset, train_indices, validation_indices):
    """Print and verify dataset sizes and class distributions."""

    print("FASHION-MNIST DATASET VERIFICATION")
    print("-" * 50)

    print(f"\nOriginal training set : {len(train_dataset):,}")
    print(f"Original test set     : {len(test_dataset):,}")

    print(f"\nTraining subset       : {len(train_indices):,}")
    print(f"Validation subset     : {len(validation_indices):,}")
    print(f"Test set              : {len(test_dataset):,}")

    assert len(train_dataset) == 60_000
    assert len(test_dataset) == 10_000

    assert len(train_indices) == 54_000
    assert len(validation_indices) == 6_000

    print("\nDataset size checks: PASSED")

    class_names = train_dataset.classes

    print("\nClass distribution:")
    print("-" * 50)

    train_labels = train_dataset.targets.numpy()[train_indices]
    validation_labels = train_dataset.targets.numpy()[validation_indices]

    for class_id, class_name in enumerate(class_names):
        train_count = (train_labels == class_id).sum()
        validation_count = (validation_labels == class_id).sum()

        print(
            f"{class_id:2d}  "
            f"{class_name:<15} "
            f"train={train_count:5d}  "
            f"validation={validation_count:4d}"
        )

    print("\nTest set has NOT been used for model selection.")

# Main

def main():
    train_dataset, test_dataset = load_fashion_mnist()

    train_indices, validation_indices = create_train_validation_split(train_dataset)

    verify_split(
        train_dataset,
        test_dataset,
        train_indices,
        validation_indices
    )

if __name__ == "__main__":
    main()