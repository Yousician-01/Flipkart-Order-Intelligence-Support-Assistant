# Part 2 — Product Image Classifier

## Objective

Flipkart's catalog team sometimes receives product images without a category
tag, or with a suspicious mismatch. This Part builds a CNN classifier using a
pretrained convolutional backbone as a feature extractor and a new classifier
head for the target catalog categories.

The trained artifact, `models/product_classifier.pt`, is consumed in Part 3 by
the `classify_product_image` tool. Part 2 is independent of Part 1's
return-risk data and model.

## Workflow at a Glance

```text
Fashion-MNIST → verification → stratified split → ImageNet preprocessing
→ pretrained ResNet-18 → frozen feature extraction → cached features
→ classifier-head training → validation selection → test evaluation
→ confusion analysis → serialization → PNG export → inference verification
```

---

## Task 1 — Fashion-MNIST Dataset

The required Fashion-MNIST dataset from Zalando Research was used. It contains
70,000 grayscale 28 × 28 images: 60,000 training images, 10,000 test images,
and ten product categories.

| Label | Category |
| ---: | --- |
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

The dataset was loaded with:

```python
torchvision.datasets.FashionMNIST(root=..., train=True, download=True)
```

A stratified validation split with `random_state=42` was made from the
original 60,000-image training set. The test split was kept completely
separate from model selection.

| Split | Images | Per class |
| --- | ---: | ---: |
| Original training set | 60,000 | 6,000 |
| Training subset | 54,000 | 5,400 |
| Validation subset | 6,000 | 600 |
| Test set | 10,000 | 1,000 |

> **Answer:** The model was selected using the 6,000-image validation set. The
> untouched 10,000-image test set was used only for final evaluation.

---

## Task 2 — Preprocessing

Fashion-MNIST images are grayscale (`28 × 28 × 1`) while ResNet-18 requires
three-channel input. The grayscale channel is replicated, images are resized
to `224 × 224 × 3`, converted to tensors, and normalized with ImageNet values.

```text
28 × 28 × 1 → 28 × 28 × 3 → 224 × 224 × 3 → normalized tensor
```

| Statistic | Value |
| --- | --- |
| Mean | `[0.485, 0.456, 0.406]` |
| Standard deviation | `[0.229, 0.224, 0.225]` |

| Split | Transform |
| --- | --- |
| Training | Grayscale → 3 channels → `Resize(224, 224)` → `RandomHorizontalFlip` → `ToTensor` → ImageNet normalization |
| Validation / test | Grayscale → 3 channels → `Resize(224, 224)` → `ToTensor` → ImageNet normalization |

No random augmentation is applied to validation or test images.

> **Answer:** Transform verification passed: a `28 × 28` original image becomes
> a `3 × 224 × 224` tensor in both training and evaluation pipelines.

---

## Task 3 — Transfer-Learning Model

A pretrained ImageNet ResNet-18 was selected. Its original classifier was
replaced with a new 10-class linear layer.

```text
ResNet-18 backbone → 512-dimensional feature vector → Linear(512 → 10)
→ Fashion-MNIST class
```

The initial backbone was frozen; only `fc.weight` and `fc.bias` were trainable.

| Parameter | Count / status |
| --- | --- |
| Total parameters | 11,181,642 |
| Trainable parameters | 5,130 |
| Calculation | `512 × 10 + 10 = 5,130` |

### Training configuration

| Configuration | Value |
| --- | --- |
| Backbone / weights | ResNet-18 / ImageNet |
| Input size / classes | 224 × 224 × 3 / 10 |
| Batch size | 64 |
| Optimizer / learning rate | Adam / 0.001 |
| Epochs / loss | 10 / `CrossEntropyLoss` |
| Initial trainable layers | Classifier head only |

### Feature caching

Because the backbone is frozen, its feature extractor does not change during classifier-head training. The transformed training and validation images were therefore passed through the backbone once and their resulting 512-dimensional features were cached for head training. The cached 512-dimensional vectors are:

| Cached data | Shape | Artifact |
| --- | ---: | --- |
| Training features | 54,000 × 512 | `outputs/features/train_features.pt` |
| Validation features | 6,000 × 512 | `outputs/features/validation_features.pt` |

> **Answer:** Caching separates the expensive CNN feature-extraction pass from
> the inexpensive classifier-head training stage.

---

## Task 4 — Fine-Tuning Decision

The classifier head was trained for ten epochs using cached features.

| Epoch | Validation accuracy | Epoch | Validation accuracy |
| ---: | ---: | ---: | ---: |
| 1 | 87.10% | 6 | 88.33% |
| 2 | 88.45% | 7 | 88.92% |
| 3 | 88.55% | 8 | **89.60%** |
| 4 | 88.63% | 9 | 89.50% |
| 5 | 88.97% | 10 | 89.23% |

> **Answer:** The best validation accuracy was **89.60%** at epoch 8. Since
> fine-tuning is required only below 80%, no late ResNet layers were unfrozen.

---

## Task 5 — Final Test Evaluation

The untouched 10,000-image Fashion-MNIST test set was evaluated after
validation-based model selection.

| Metric | Result |
| --- | ---: |
| Test accuracy | 88.91% |

> **Answer:** The model exceeds the required 80% test-accuracy threshold by
> **8.91 percentage points** and was not tuned against the test set.

### Confusion matrix

Rows are actual classes and columns are predictions, using labels 0–9 above.

| Actual \ Predicted | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 857 | 6 | 17 | 36 | 4 | 1 | 72 | 0 | 6 | 1 |
| 1 | 1 | 978 | 1 | 16 | 2 | 0 | 1 | 0 | 1 | 0 |
| 2 | 13 | 0 | 849 | 7 | 75 | 0 | 54 | 0 | 2 | 0 |
| 3 | 18 | 7 | 15 | 891 | 30 | 0 | 39 | 0 | 0 | 0 |
| 4 | 2 | 0 | 53 | 34 | 845 | 0 | 63 | 0 | 3 | 0 |
| 5 | 0 | 0 | 0 | 0 | 0 | 951 | 1 | 29 | 2 | 17 |
| 6 | 146 | 2 | 50 | 36 | 113 | 1 | 646 | 0 | 5 | 1 |
| 7 | 0 | 0 | 0 | 0 | 0 | 19 | 0 | 937 | 3 | 41 |
| 8 | 5 | 0 | 0 | 3 | 1 | 3 | 7 | 0 | 979 | 2 |
| 9 | 0 | 0 | 0 | 1 | 1 | 11 | 0 | 28 | 1 | 958 |

The matrix was generated directly from real held-out test predictions.

### Per-class precision and recall

| Class | Precision | Recall |
| --- | ---: | ---: |
| T-shirt/top | 82.25% | 85.70% |
| Trouser | 98.49% | 97.80% |
| Pullover | 86.19% | 84.90% |
| Dress | 87.01% | 89.10% |
| Coat | 78.90% | 84.50% |
| Sandal | 96.45% | 95.10% |
| Shirt | 73.16% | 64.60% |
| Sneaker | 94.27% | 93.70% |
| Bag | 97.70% | 97.90% |
| Ankle boot | 93.92% | 95.80% |

> **Answer:** **Shirt** is the weakest class (64.60% recall, 73.16% precision).
> Trouser, Bag, Ankle boot, Sandal, and Sneaker perform particularly strongly.

---

## Task 6 — Confusion Patterns

### Shirt ↔ T-shirt/top

The strongest confusion is Shirt and T-shirt/top: 146 actual Shirt images
were predicted as T-shirt/top and 72 actual T-shirt/top images as Shirt. Both
classes are short upper-body garments with similar silhouettes; at 28 × 28,
fine details such as neckline, collar, sleeve shape, and garment cut are hard
to distinguish.

### Shirt ↔ Coat

Another significant pair is Shirt and Coat: 113 actual Shirt images were
predicted as Coat and 63 actual Coat images as Shirt. Similar broad outlines
and low resolution obscure coat-specific outer-layer details. Pullover and
Coat also overlap substantially (75 Pullover → Coat and 53 Coat → Pullover),
illustrating the difficulty of low-resolution upper-body garments.

---

## Task 7 — Model Artifact

The final weights are saved as the ResNet-18 classifier `state_dict` at
`models/product_classifier.pt` and can be reconstructed with the training
architecture:

```python
model = build_model()
state_dict = torch.load("models/product_classifier.pt", map_location=device)
model.load_state_dict(state_dict)
model.eval()
```

> **Answer:** The artifact was successfully reloaded and used for
> single-image inference.

## Task 8 — Single-Image Prediction

`predict.py` implements `predict_image(image_path)`, which returns:

```python
{"predicted_class": ..., "confidence": ...}
```

```text
Input image → grayscale conversion → 3 channels → resize to 224 × 224
→ ImageNet normalization → ResNet-18 → softmax → class + confidence
```

This is the inference path Part 3 will use for `classify_product_image`.

## Task 9 — Real Test-Set Sample Image Export

Fashion-MNIST stores original images as raw IDX data rather than image files.
To support Part 3's `image_path` input, five real held-out test images were
exported by `export_samples.py` to `data/sample_images/` as 28 × 28 grayscale
PNGs. Filenames retain test index and true label, such as
`00000_Ankle_boot.png`.

> **Answer:** They are real Fashion-MNIST test images, not generated images or
> substitutes. `predict.py` applies preprocessing later.

### End-to-end inference verification

The exported `data/sample_images/00000_Ankle_boot.png` was tested through the
saved artifact.

| Field | Result |
| --- | --- |
| Prediction | Ankle boot |
| Confidence | 0.9945 |

```text
Real test PNG → predict.py → models/product_classifier.pt
→ predicted category + confidence
```

> **Answer:** The full Part 2 → Part 3 inference interface was verified.

---

## Outputs and Artifacts

| Artifact | Purpose |
| --- | --- |
| `data.py` | Dataset loading, split, transforms, and DataLoaders |
| `model.py` | ResNet-18 architecture and transfer-learning configuration |
| `train.py` | Feature extraction, caching, and classifier training |
| `evaluate.py` | Final test evaluation |
| `predict.py` | Single-image inference |
| `export_samples.py` | Export real test images as PNG files |
| `models/product_classifier.pt` | Final classifier artifact |
| `data/sample_images/*.png` | Real test images for Part 3 |
| `outputs/confusion_matrix.csv` | Final 10 × 10 confusion matrix |
| `outputs/per_class_metrics.csv` | Per-class precision and recall |
| `outputs/evaluation_summary.txt` | Final test accuracy |
| `outputs/features/` | Cached frozen-backbone feature vectors |

## Engineering Decisions

- **ResNet-18:** A standard pretrained CNN that supports transfer learning
  while staying relatively lightweight.
- **Frozen backbone:** The ImageNet representation is a fixed feature extractor,
  reducing trainable parameters and initial compute.
- **Cached features:** Frozen outputs do not change, so caching prevents the
  same CNN calculations every epoch.
- **Separate transforms:** Training augmentation may improve robustness, while
  validation and test preprocessing must be deterministic.
- **No fine-tuning:** 89.60% validation accuracy already exceeded the 80%
  threshold specified for fine-tuning.
- **Untouched test set:** Validation was used for model selection, leaving a
  final unbiased performance estimate.
- **Exported PNGs:** Part 3 needs real image paths; raw Fashion-MNIST IDX files
  cannot be supplied directly.
- **Evaluation transform in inference:** Matching test-time preprocessing avoids
  training/inference representation discrepancies.

## Part 2 Requirement Coverage

| Requirement | Status |
| --- | --- |
| Fashion-MNIST and standard 60,000 / 10,000 split | ✅ |
| Stratified 54,000 / 6,000 split; test untouched | ✅ |
| Grayscale → 3 channels, resize, ImageNet normalization | ✅ |
| Pretrained frozen ResNet-18 and cached features | ✅ |
| Adam classifier-head training | ✅ |
| Validation accuracy ≥ 80%; fine-tuning documented | ✅ — 89.60%; not required |
| Final test accuracy ≥ 80% | ✅ — 88.91% |
| Full confusion matrix and per-class metrics | ✅ |
| Two real confusion pairs analyzed | ✅ |
| Saved model and single-image inference | ✅ |
| At least five real test PNGs exported | ✅ |
| Part 3 inference path verified | ✅ |

## Conclusion

> **Part 2 is complete.** The ResNet-18 transfer-learning classifier achieved
> **89.60%** best validation accuracy and **88.91%** final test accuracy without
> fine-tuning. Its most notable remaining errors involve Shirt, particularly
> Shirt ↔ T-shirt/top and Shirt ↔ Coat. The saved model,
> documented `predict.py` inference path, and exported real test images are
> ready for Part 3's `classify_product_image` tool.
