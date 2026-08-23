from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Config

RANDOM_STATE = 42
VALIDATION_SIZE = 6_000

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
FASHION_MNIST_DIR = DATA_DIR / "fashion_mnist"

IMAGE_SIZE = 224
BATCH_SIZE = 64
VALIDATION_SIZE = 6_000

NUM_WORKERS = 0

# ImageNet normalization used by the pretrained ResNet-18.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# load dataset

def load_fashion_mnist():
    """
    Load the standard Fashion-MNIST train and test splits.

    Returns:
        train_dataset: 60,000-image training dataset
        test_dataset: 10,000-image test dataset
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

    The test set is never involved in this split.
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

# Image transforms

def get_train_transform():
    """
    Transform pipeline used during classifier training.

    Fashion-MNIST is grayscale, while ResNet-18 expects
    three-channel RGB input.
    """

    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])


def get_eval_transform():
    """
    Deterministic preprocessing used for validation and test.
    """

    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])

# DataLoader creation

def get_dataloaders(
    train_dataset,
    test_dataset,
    train_indices,
    validation_indices,
    batch_size=BATCH_SIZE,
):
    """
    Create training, validation, and test DataLoaders.

    Training receives the training transform.
    Validation and test receive deterministic transforms.
    """

    # Separate dataset objects are used so that training
    # augmentation does not affect validation.
    train_data = datasets.FashionMNIST(
        root=FASHION_MNIST_DIR,
        train=True,
        transform=get_train_transform(),
        download=False,
    )

    validation_data = datasets.FashionMNIST(
        root=FASHION_MNIST_DIR,
        train=True,
        transform=get_eval_transform(),
        download=False,
    )

    test_data = datasets.FashionMNIST(
        root=FASHION_MNIST_DIR,
        train=False,
        transform=get_eval_transform(),
        download=False,
    )

    train_subset = Subset(
        train_data,
        train_indices,
    )

    validation_subset = Subset(
        validation_data,
        validation_indices,
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
    )

    validation_loader = DataLoader(
        validation_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    return train_loader, validation_loader, test_loader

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

# Transform verification

def verify_transforms():
    """
    Verify that a Fashion-MNIST image is converted into
    the expected ResNet-18 input representation.
    """

    dataset = datasets.FashionMNIST(
        root=FASHION_MNIST_DIR,
        train=True,
        download=False,
    )

    image, label = dataset[0]

    train_transform = get_train_transform()
    eval_transform = get_eval_transform()

    train_image = train_transform(image)
    eval_image = eval_transform(image)

    print("TRANSFORM VERIFICATION")
    print("-" * 50)

    print(f"\nOriginal image:")
    print(f"  Shape: {np.array(image).shape}")
    print(f"  Label: {label}")

    print("\nTransformed image:")
    print(f"  Train shape: {tuple(train_image.shape)}")
    print(f"  Eval shape : {tuple(eval_image.shape)}")

    print(f"\nExpected shape: (3, {IMAGE_SIZE}, {IMAGE_SIZE})")

    assert train_image.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert eval_image.shape == (3, IMAGE_SIZE, IMAGE_SIZE)

    print("\nTransform checks: PASSED")

# Main

def main():
    train_dataset, test_dataset = load_fashion_mnist()

    train_indices, validation_indices = (create_train_validation_split(train_dataset))

    verify_split(
        train_dataset,
        test_dataset,
        train_indices,
        validation_indices
    )

    verify_transforms()

if __name__ == "__main__":
    main()