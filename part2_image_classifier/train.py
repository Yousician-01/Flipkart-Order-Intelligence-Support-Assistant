from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from data import (
    create_train_validation_split,
    get_dataloaders,
    load_fashion_mnist,
)
from model import build_model, extract_backbone_features

# Config

RANDOM_STATE = 42

BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 10

PROJECT_ROOT = Path(__file__).resolve().parent

FEATURE_DIR = PROJECT_ROOT / "outputs" / "features"
FEATURE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = PROJECT_ROOT / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Feature extraction

@torch.no_grad()
def extract_features(model, loader, device):
    """
    Run the frozen ResNet backbone once over a dataset and
    cache its 512-dimensional feature vectors.

    The classifier head is excluded from the features.
    """

    model.eval()

    features = []
    labels = []

    for images, batch_labels in loader:
        images = images.to(device)

        batch_features = extract_backbone_features(model, images)

        features.append(batch_features.cpu())
        labels.append(batch_labels)

    return (
        torch.cat(features),
        torch.cat(labels),
    )


def cache_features(model, train_loader, validation_loader):
    """
    Extract and save train/validation features.
    """

    print("\nExtracting training features...")

    train_features, train_labels = extract_features(model, train_loader, DEVICE)

    print("Extracting validation features...")

    validation_features, validation_labels = extract_features(model, validation_loader, DEVICE)

    train_path = FEATURE_DIR / "train_features.pt"
    validation_path = FEATURE_DIR / "validation_features.pt"

    torch.save(
        {
            "features": train_features,
            "labels": train_labels,
        },
        train_path,
    )

    torch.save(
        {
            "features": validation_features,
            "labels": validation_labels,
        },
        validation_path,
    )

    print("\nFeature extraction complete.")

    print(
        f"Training features   : "
        f"{tuple(train_features.shape)}"
    )

    print(
        f"Validation features : "
        f"{tuple(validation_features.shape)}"
    )

    print(f"\nSaved:")
    print(f"  {train_path}")
    print(f"  {validation_path}")

    return (
        train_features,
        train_labels,
        validation_features,
        validation_labels,
    )

# Classifier training 

def train_classifier(
    model,
    train_features,
    train_labels,
    validation_features,
    validation_labels,
):
    """
    Train only the new classifier head using cached features.
    """

    classifier = model.fc.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        classifier.parameters(),
        lr=LEARNING_RATE,
    )

    train_features = train_features.to(DEVICE)
    train_labels = train_labels.to(DEVICE)

    validation_features = validation_features.to(DEVICE)
    validation_labels = validation_labels.to(DEVICE)

    best_validation_accuracy = 0.0
    best_state = None

    print("CLASSIFIER TRAINING")
    print("-" * 50)

    print(f"\nDevice        : {DEVICE}")
    print(f"Batch size    : {BATCH_SIZE}")
    print(f"Optimizer     : Adam")
    print(f"Learning rate : {LEARNING_RATE}")
    print(f"Epochs        : {EPOCHS}")

    for epoch in range(EPOCHS):

        classifier.train()

        # Shuffle the feature indices rather than moving the entire dataset through the CNN again.
        permutation = torch.randperm(len(train_features), device=DEVICE)

        total_loss = 0.0

        for start in range(0, len(train_features), BATCH_SIZE):
            indices = permutation[start:start + BATCH_SIZE]

            batch_features = train_features[indices]
            batch_labels = train_labels[indices]

            optimizer.zero_grad()

            logits = classifier(batch_features)

            loss = criterion(logits, batch_labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(indices)

        average_loss = total_loss / len(train_features)

        # Validation

        classifier.eval()

        with torch.no_grad():
            validation_logits = classifier(validation_features)

            validation_predictions = (validation_logits.argmax(dim=1))

            validation_accuracy = (
                validation_predictions == validation_labels
            ).float().mean().item()

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in classifier.state_dict().items()
            }

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Loss: {average_loss:.4f} | "
            f"Validation Accuracy: "
            f"{validation_accuracy:.4f}"
        )

    # Restore best validation checkpoint.
    if best_state is not None:
        classifier.load_state_dict(best_state)

    print("\nBest validation accuracy:")
    print(f"{best_validation_accuracy:.4f}")

    return best_validation_accuracy

# main

def main():

    print("PART 2 - FEATTURE EXTRACTION TRAINING")
    print("-"*50)
    print(f"\nUsing device: {DEVICE}")

    # Load datasets and create split

    train_dataset, test_dataset = load_fashion_mnist()

    train_indices, validation_indices = (create_train_validation_split(train_dataset))

    train_loader, validation_loader, _ = get_dataloaders(
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        train_indices=train_indices,
        validation_indices=validation_indices,
        batch_size=BATCH_SIZE
    )

    # Build frozen transfer-learning model

    model = build_model().to(DEVICE)

    # Cache frozen backbone features

    (
        train_features,
        train_labels,
        validation_features,
        validation_labels,
    ) = cache_features(
        model,
        train_loader,
        validation_loader,
    )

    # Train classifier head

    best_validation_accuracy = train_classifier(
        model=model,
        train_features=train_features,
        train_labels=train_labels,
        validation_features=validation_features,
        validation_labels=validation_labels
    )

    # Save feature-extraction checkpoint

    checkpoint_path = (Path(__file__).resolve().parent.parent / "models")

    torch.save(model.state_dict(), checkpoint_path)

    print("FEATURE EXTRACTION COMPLETE")
    print("-" * 50)

    print(
        f"\nBest validation accuracy: "
        f"{best_validation_accuracy:.4f}"
    )

    print(f"\nCheckpoint saved to:")
    print(f"  {checkpoint_path}")

    print("\nTest set has NOT been evaluated.")
  


if __name__ == "__main__":
    main()