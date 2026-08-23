import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

NUM_CLASSES = 10

def build_model():
    """
    Build a ResNet-18 transfer-learning model.

    The pretrained ImageNet backbone is frozen initially.
    Only the newly attached 10-class classifier head is trainable.
    """

    # Load ResNet-18 with pretrained ImageNet weights.
    model = resnet18(weights=ResNet18_Weights.DEFAULT)

    # Freeze the entire pretrained backbone.
    for parameter in model.parameters():
        parameter.requires_grad = False

    #Replace the original ImageNet classifier
    num_features = model.fc.in_features

    model.fc = nn.Linear(
        num_features,
        NUM_CLASSES
    )

    return model

def extract_backbone_features(model, images):
    """
    Extract the 512-dimensional feature representation produced
    by the frozen ResNet-18 backbone.

    The classifier head is deliberately excluded.
    """

    x = model.conv1(images)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)

    x = model.layer1(x)
    x = model.layer2(x)
    x = model.layer3(x)
    x = model.layer4(x)

    x = model.avgpool(x)

    x = torch.flatten(x, 1)

    return x


def get_trainable_parameters(model):
    """
    Return only parameters that should be optimized.
    """

    return [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]

def unfreeze_late_layers(model):
    """
    Unfreeze the late ResNet layers for fine-tuning.

    Early and middle layers remain frozen.
    The final residual block (layer4) and classifier head
    become trainable.
    """

    # Keep layers 1-3 frozen.
    for parameter in model.layer1.parameters():
        parameter.requires_grad = False

    for parameter in model.layer2.parameters():
        parameter.requires_grad = False

    for parameter in model.layer3.parameters():
        parameter.requires_grad = False

    # Unfreeze the late convolutional block.
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    # Keep classifier head trainable.
    for parameter in model.fc.parameters():
        parameter.requires_grad = True


def count_parameters(model):
    """
    Return total and trainable parameter counts.
    """

    total_parameters = sum(parameter.numel() for parameter in model.parameters())

    trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

    return total_parameters, trainable_parameters

if __name__ == "__main__":
    model = build_model()

    total, trainable = count_parameters(model)

    print("RESNET-18 TRANSFER LEARNING MODEL")
    print("-" * 60)

    print(f"\nTotal parameters     : {total:,}")
    print(f"Trainable parameters : {trainable:,}")

    print("\nTrainable layers:")
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            print(f"  {name}")

    print("\nModel creation successful.")