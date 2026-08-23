from pathlib import Path

from PIL import Image
from torchvision import datasets


 
# Config
 

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FASHION_MNIST_DIR = DATA_DIR / "fashion_mnist"
SAMPLE_DIR = DATA_DIR / "sample_images"

NUM_SAMPLES = 5


# Fashion-MNIST class names.
CLASS_NAMES = [
    "T-shirt_top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle_boot",
]


# Specific test-set indices chosen to cover
# different Fashion-MNIST classes.
SAMPLE_INDICES = [0, 1, 2, 3, 4]

 
# Dataset loading
 

def load_test_dataset():
    """
    Load the original Fashion-MNIST test split.

    This is the same 10,000-image test split used during
    final evaluation.
    """

    return datasets.FashionMNIST(
        root=FASHION_MNIST_DIR,
        train=False,
        download=False,
    )

 
# Sample export
 

def export_samples(dataset):
    """
    Export real Fashion-MNIST test images as PNG files.
    """

    SAMPLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    exported = []

    for index in SAMPLE_INDICES:

        image, label = dataset[index]

        class_name = CLASS_NAMES[label]

        filename = (
            f"{index:05d}_{class_name}.png"
        )

        output_path = SAMPLE_DIR / filename

        # Fashion-MNIST returns a PIL grayscale image.
        # Save the actual test image without model preprocessing.
        image.save(output_path)

        exported.append(
            {
                "index": index,
                "label": class_name,
                "path": output_path,
            }
        )

    return exported


# Verification
 

def verify_exports(exported):
    """
    Verify that all exported files exist and are actual
    image files.
    """

    print("\nFASHION-MNIST SAMPLE IMAGE EXPORT")
    print("-" * 60)

    print(f"\nExported samples: {len(exported)}")

    for item in exported:

        path = item["path"]

        with Image.open(path) as image:
            width, height = image.size
            mode = image.mode

        print(
            f"\nIndex      : {item['index']}"
            f"\nTrue label : {item['label']}"
            f"\nFile       : {path}"
            f"\nSize       : {width} × {height}"
            f"\nMode       : {mode}"
        )

        assert path.exists()
        assert path.suffix.lower() == ".png"
        assert (width, height) == (28, 28)
        assert mode == "L"

    assert len(exported) >= NUM_SAMPLES

    print("\nSample export checks: PASSED")
    print("-" * 50)

 
# Main

def main():

    dataset = load_test_dataset()

    print(
        f"Test dataset size: {len(dataset):,}"
    )

    assert len(dataset) == 10_000

    exported = export_samples(dataset)

    verify_exports(exported)


if __name__ == "__main__":
    main()