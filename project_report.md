# Deep Learning Project Report: Tree Nuts Image Classification

## 1. Project Title
**Tree Nuts Image Classification Using Convolutional Neural Networks (PyTorch & Flask Analytics Dashboard)**

---

## 2. Overview
This project addresses the multiclass visual classification of **10 tree nut species** (`almonds`, `brazil nuts`, `cashews`, `coconut`, `hazelnuts`, `macadamia`, `pecans`, `pine nuts`, `pistachios`, and `walnuts`). Following a modular Deep Learning engineering workflow, we:
1. Explore and validate the raw image dataset (`loading_and_exploration.py`, `load_data.py`).
2. Build a consistent PyTorch image preprocessing and mini-batch loading pipeline (`preprocess.py`).
3. Implement and compare a **Baseline Multi-Layer Perceptron (`TreeNutMLP`)** against a **4-Block Convolutional Neural Network (`TreeNutCNN`)** (`model.py`).
4. Train both models from scratch on the training split and track validation performance (`train.py`).
5. Evaluate generalization on the held-out test split with confusion matrices, precision, recall, F1-score, and error analysis (`evaluate.py`).
6. Serve an interactive Flask + Chart.js analytics dashboard and live image prediction interface (`app.py`).

---

## 3. Learning Outcomes
- **Data Engineering**: Automated discovery of train/valid/test splits, image integrity checks, and class imbalance quantification.
- **Image Preprocessing**: Understanding RGB channel enforcement, spatial resizing, tensor conversion, channel-wise normalization, and data augmentation.
- **Architectural Comparison**: Observing empirically why MLPs struggle with high-dimensional spatial images while CNNs achieve higher accuracy with ~17.5× fewer parameters.
- **Evaluation Rigor**: Interpreting multiclass confusion matrices, macro-averaged F1-scores, and per-class accuracy on small test splits.
- **Full-Stack ML Deployment**: Connecting PyTorch inference to a responsive web dashboard.

---

## 4. Dataset Description
- **Dataset**: Tree Nuts Image Classification (Kaggle, `gpiosenka/tree-nuts-image-classification`)
- **Location**: `D:\DL PROJECT\Tree Nuts Image Classification`
- **Format & Color Mode**: 100% JPEG images in RGB color mode.
- **Resolution**: Uniformly 224×224 pixels across all 1,263 images.
- **Readability**: 1,263 readable images, 0 corrupted/unreadable images.

---

## 5. Dataset Statistics (Measured)
All statistics below were computed directly from the dataset files by `loading_and_exploration.py` and `load_data.py`:

| Metric | Observed Value |
|---|---|
| Total Images | 1,263 |
| Training Images | 1,163 (92.1%) |
| Validation Images | 50 (4.0% — 5 per class) |
| Testing Images | 50 (4.0% — 5 per class) |
| Number of Classes | 10 |
| Largest Class (Overall) | `pecans` (171 total: 161 train, 5 valid, 5 test) |
| Smallest Class (Overall) | `coconut` (104 total: 94 train, 5 valid, 5 test) |
| Imbalance Ratio (Max/Min) | 1.644× (Moderately imbalanced) |

### Class-Wise Training Counts
- `almonds`: 109 | `brazil nuts`: 138 | `cashews`: 136 | `coconut`: 94 | `hazelnuts`: 120
- `macadamia`: 101 | `pecans`: 161 | `pine nuts`: 98 | `pistachios`: 110 | `walnuts`: 96

---

## 6. Project Structure
The project is organized into clean, single-responsibility modules:
- `loading_and_exploration.py` — Existing dataset explorer generating `dataset_summary.json`, `image_metadata.csv`, `dataset_structure.txt`, and exploration plots.
- `load_data.py` — Reads exploration outputs and builds the live folder hierarchy and sample image records.
- `preprocess.py` — Defines PyTorch `transforms` and `DataLoader`s for train/valid/test splits and single-image inference.
- `model.py` — Defines `TreeNutMLP` and `TreeNutCNN` plus parameter-counting and layer-shape inspection utilities.
- `train.py` — Trains both models with `CrossEntropyLoss` and `Adam`, saves best checkpoints, and plots training curves.
- `evaluate.py` — Evaluates checkpoints on `test/`, generates confusion matrices and classification reports, and saves plots to `static/charts/`.
- `app.py` — Flask server providing 8 dashboard pages and JSON/prediction APIs.

---

## 7. Data Loading and Exploration
`loading_and_exploration.py` recursively inspects `train/`, `valid/`, and `test/` folders, verifies every image with Pillow, records width, height, aspect ratio, color mode, format, and file size into `exploration_output/image_metadata.csv`, and writes `exploration_output/dataset_summary.json`. `load_data.py` reuses these outputs without duplicating or moving the dataset.

![Train Class Distribution](exploration_output/class_distribution_train.png)

---

## 8. Preprocessing
In `preprocess.py`, every image undergoes:
1. **RGB Enforcement (`Image.convert("RGB")`)**: Guarantees 3 color channels.
2. **Spatial Resizing (`Resize((128, 128))`)**: Ensures uniform tensor dimensions `(3, 128, 128)` for batching and fast CPU training.
3. **Training Augmentation (`RandomHorizontalFlip(0.5)`, `RandomRotation(15)`)**: Applied only to the training split to reduce overfitting on 1,163 images.
4. **Tensor Conversion (`ToTensor()`)**: Converts `[0, 255]` uint8 pixels to `[0.0, 1.0]` float32 tensors in `(C, H, W)` layout.
5. **Channel-Wise Normalization (`Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))`)**: Stabilizes gradient flow for `Adam`.
6. **Mini-Batch Loading (`DataLoader`, `batch_size=32`, `shuffle=True` for train)**: Enables efficient mini-batch SGD and prevents order memorization.

---

## 9. MLP Architecture (Baseline)
`TreeNutMLP` flattens the `(B, 3, 128, 128)` input tensor into `(B, 49152)` and passes it through `Linear(49152, 512) -> ReLU -> Dropout(0.3) -> Linear(512, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 10)`.
- **Total Parameters**: **25,233,290**
- **Limitation for Image Data**: Flattening destroys 2D spatial locality between neighboring pixels and creates over 25 million weights in the first layer alone, leading to severe overfitting and poor translation invariance.

---

## 10. CNN Architecture (Main Model)
`TreeNutCNN` preserves 2D spatial structure using 4 convolutional blocks (`Conv2d 3x3, padding=1` + `BatchNorm2d` + `ReLU` + `MaxPool2d(2)`), followed by `AdaptiveAvgPool2d((4, 4))`, `Flatten()`, `Linear(4096, 256) -> ReLU -> Dropout(0.4) -> Linear(256, 10)`.
- **Total Parameters**: **1,440,778** (~17.5× fewer parameters than the MLP baseline).

---

## 11. Layer-Wise Tensor Shape Explanation (CNN)

| Layer | Output Tensor Shape | Purpose |
|---|---|---|
| Input Tensor | `(B, 3, 128, 128)` | Normalized RGB image mini-batch |
| Conv Block 1 (`3 -> 32`) + Pool | `(B, 32, 64, 64)` | Low-level edges & color gradients |
| Conv Block 2 (`32 -> 64`) + Pool | `(B, 64, 32, 32)` | Shell/kernel surface textures |
| Conv Block 3 (`64 -> 128`) + Pool | `(B, 128, 16, 16)` | Mid-level nut curves & ridges |
| Conv Block 4 (`128 -> 256`) + Pool | `(B, 256, 8, 8)` | High-level semantic nut features |
| `AdaptiveAvgPool2d((4, 4))` | `(B, 256, 4, 4)` | Fixed spatial grid before flattening |
| `Flatten()` | `(B, 4096)` | 1D feature vector |
| `Linear(4096 -> 256) + ReLU + Dropout(0.4)` | `(B, 256)` | Regularized feature combination |
| `Linear(256 -> 10)` | `(B, 10)` | Raw class logits for 10 nut species |

---

## 12. Training Configuration
- **Loss Function**: `CrossEntropyLoss`
- **Optimizer**: `Adam` (`lr = 0.001`)
- **Epochs**: 15
- **Batch Size**: 32
- **Random Seed**: 42
- **Device**: CPU (`torch 2.14.0+cpu`)

---

## 13. Training Pipeline
For each epoch, `train.py` runs a training pass (`model.train()`, gradient updates) followed by a validation pass (`model.eval()`, `torch.no_grad()`). The checkpoint with the highest validation accuracy (breaking ties by lowest validation loss) is saved to `saved_models/best_cnn.pth` and `saved_models/best_mlp.pth`.

![Training Accuracy Curves](static/charts/training_accuracy_curves.png)
![Training Loss Curves](static/charts/training_loss_curves.png)
![MLP vs CNN Comparison](static/charts/mlp_vs_cnn_comparison.png)

---

## 14. Evaluation Methodology
`evaluate.py` loads the best saved checkpoints and evaluates them on the unseen `test/` split (50 images, 5 per class) without augmentation. It computes test loss, overall test accuracy, raw and normalized multiclass confusion matrices, per-class precision/recall/F1-score, per-class accuracy, and collects correctly and incorrectly classified test image examples.

---

## 15. Frontend Dashboard Description
The Flask dashboard (`app.py`, `templates/`, `static/`) uses a dark navy/purple vertical sidebar with custom tree-nut SVG branding and a light lavender/white card workspace. It provides 8 functional views:
- **Dashboard (`/`)**: 8 dynamic KPI cards, interactive Chart.js class distribution bar chart, live folder tree, real sample images, key insights, and class-wise table.
- **Dataset Information (`/dataset`) & Data Exploration (`/exploration`)**: Split doughnut chart, Matplotlib plots, and sample gallery.
- **Preprocessing (`/preprocessing`)**: Documented transformation pipeline and tensor specs.
- **Model (`/model`)**: MLP vs. CNN parameter counts and layer-wise tensor shape tables.
- **Training (`/training`)**: Interactive Chart.js training/validation curves and epoch-wise log.
- **Evaluation (`/evaluation`)**: Confusion matrix heatmaps, classification report, per-class charts, and error examples.
- **Predict (`/predict`)**: Drag-and-drop image upload with live probability bar chart.

---

## 16. Prediction Workflow
1. User uploads an image on `/predict` (or POSTs to `/api/predict`).
2. Backend validates the file with Pillow (`Image.verify()`) and converts it to RGB.
3. `preprocess_single_image()` applies the exact evaluation transforms (`128×128` resize, `ToTensor`, `Normalize`).
4. Trained `TreeNutCNN` (or `TreeNutMLP`) computes logits and `softmax` probabilities across all 10 classes.
5. Frontend renders the uploaded preview, predicted class, confidence percentage, and a horizontal probability bar chart.

---

## 17. Results (Experimentally Obtained)

| Model | Parameters | Best Val Accuracy | Test Loss | Test Accuracy |
|---|---:|---:|---:|---:|
| **TreeNutMLP (Baseline)** | 25,233,290 | 18.00% (Epoch 2) | 2.2628 | 10.00% (5/50) |
| **TreeNutCNN (Main)** | 1,440,778 | 44.00% (Epoch 7 & 11) | 1.8173 | 40.00% (20/50) |

- **CNN Macro-Averaged Test Metrics**: Precision = **44.89%**, Recall = **40.00%**, F1-Score = **40.06%**.
- **CNN Per-Class Test Accuracy**: `coconut` (80.0%), `almonds` (60.0%), `pecans` (60.0%), `cashews` (40.0%), `hazelnuts` (40.0%), `pistachios` (40.0%), `brazil nuts` (20.0%), `macadamia` (20.0%), `pine nuts` (20.0%), `walnuts` (20.0%).

![CNN Confusion Matrix](static/charts/confusion_matrix_cnn.png)
![CNN Normalized Confusion Matrix](static/charts/confusion_matrix_normalized_cnn.png)
![Per-Class Metrics](static/charts/per_class_metrics_cnn.png)
![Per-Class Accuracy](static/charts/per_class_accuracy_cnn.png)
![MLP vs CNN Test Comparison](static/charts/mlp_vs_cnn_test_comparison.png)

*Note on Expected vs. Observed Results*: As expected, the CNN substantially outperformed the MLP baseline (40.00% vs. 10.00% test accuracy) with 17.5× fewer parameters. Because the CNN was trained from scratch for only 15 epochs on 1,163 images on CPU, absolute accuracy is modest (40%), which leaves clear room for improvement via transfer learning.

---

## 18. Limitations
1. **Training From Scratch on Small Data**: 1,163 training images (~94–161 per class) is relatively small for a 4-block CNN trained from random initialization.
2. **Small Validation/Test Splits**: Only 5 images per class (50 total) in `valid/` and `test/` means each single image shifts per-class accuracy by 20%.
3. **CPU Training Budget**: Training was capped at 15 epochs at 128×128 resolution for practical CPU runtime.
4. **Class Imbalance**: `pecans` (161 train) has 1.71× more training samples than `coconut` (94 train).

---

## 19. Future Improvements
1. **Transfer Learning**: Fine-tune a pretrained `ResNet18`, `EfficientNet-B0`, or `MobileNetV3` backbone (`torchvision.models`), which typically raises accuracy on this dataset above 85–95%.
2. **Learning Rate Scheduling**: Add `CosineAnnealingLR` or `ReduceLROnPlateau` and train for 30–50 epochs.
3. **Stronger Data Augmentation**: Add `ColorJitter`, `RandomResizedCrop`, and `RandomAffine` to handle varied lighting and backgrounds.
4. **Class-Weighted Loss**: Pass inverse-frequency class weights to `CrossEntropyLoss` to counter the 1.644× class imbalance.

---

## 20. References
1. Kaggle Dataset: *Tree Nuts Image Classification* by Gerry Piosenka (`https://www.kaggle.com/datasets/gpiosenka/tree-nuts-image-classification`).
2. PyTorch Documentation: `torch.nn`, `torchvision.transforms`, `torch.utils.data.DataLoader`.
3. Flask Documentation: `https://flask.palletsprojects.com/`.
4. Chart.js Documentation: `https://www.chartjs.org/`.
5. Scikit-learn Metrics: `confusion_matrix`, `classification_report`.

