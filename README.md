# COM40# Food Recognition with Transfer Learning (COM404 — CV-024)

**Student:** Ibrahem Ali  
**Course:** COM404 — From Theory to Practice  
**Project ID:** CV-024  
**Repository:** https://github.com/heemooallli-max/COM404-CV024-Ibrahem-Ali

## 1. Problem Statement
This project implements an image classification pipeline to recognize **10 food categories** using **Transfer Learning** with a pre-trained **MobileNetV2** backbone. Fine-tuning a lightweight convolutional network achieves high accuracy while keeping model size and inference latency suitable for edge and CPU-based deployment.

## 2. Dataset & Source
- **Dataset:** [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) (Bossard et al., ETH Zurich) loaded via `tensorflow_datasets` (`food101`).
- **Subset Used:** First 10 classes (`apple_pie`, `baby_back_ribs`, `baklava`, `beef_carpaccio`, `beef_tartare`, `beet_salad`, `beignets`, `bibimbap`, `bread_pudding`, `breakfast_burrito`).
- **Split:** 7,500 training images (750 per class) and 2,500 test images (250 per class).
- **Preprocessing & Augmentation:** Images resized to `224 x 224` and normalized using `mobilenet_v2.preprocess_input`. Training augmentation includes random horizontal flip, rotation (`0.15`), and zoom (`0.15`).

## 3. Methodology
- **Backbone:** `MobileNetV2` (`weights='imagenet'`, `include_top=False`).
- **Classification Head:** `GlobalAveragePooling2D()` → `Dropout(0.3)` → `Dense(10, activation='softmax')`.
- **Training Strategy:**
  - **Phase 1 (Feature Extraction):** Frozen base model, 8 epochs, `Adam(lr=1e-3)` — achieved **80.40%** validation accuracy (`val_loss: 0.5596`).
  - **Phase 2 (Fine-Tuning):** Top 30 layers unfrozen, 5 epochs, `Adam(lr=1e-5)`.

## 4. How to Run
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model and generate evaluation artifacts
python train.py

# 3. Run inference on a sample image
python predict.py --image sample_images/sample_3_bibimbap.jpg4-CV024-Ibrahem-Aliii  ```markdown
# Food Recognition with Transfer Learning (COM404 — CV-024)

**Student:** Ibrahem Ali  
**Course:** COM404 — From Theory to Practice  
**Project ID:** CV-024  
**Repository:** https://github.com/heemooallli-max/COM404-CV024-Ibrahem-Ali

## 1. Problem Statement
This project implements an image classification pipeline to recognize **10 food categories** using **Transfer Learning** with a pre-trained **MobileNetV2** backbone. Fine-tuning a lightweight convolutional network achieves high accuracy while keeping model size and inference latency suitable for edge and CPU-based deployment.

## 2. Dataset & Source
- **Dataset:** [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) (Bossard et al., ETH Zurich) loaded via `tensorflow_datasets` (`food101`).
- **Subset Used:** First 10 classes (`apple_pie`, `baby_back_ribs`, `baklava`, `beef_carpaccio`, `beef_tartare`, `beet_salad`, `beignets`, `bibimbap`, `bread_pudding`, `breakfast_burrito`).
- **Split:** 7,500 training images (750 per class) and 2,500 test images (250 per class).
- **Preprocessing & Augmentation:** Images resized to `224 x 224` and normalized using `mobilenet_v2.preprocess_input`. Training augmentation includes random horizontal flip, rotation (`0.15`), and zoom (`0.15`).

## 3. Methodology
- **Backbone:** `MobileNetV2` (`weights='imagenet'`, `include_top=False`).
- **Classification Head:** `GlobalAveragePooling2D()` → `Dropout(0.3)` → `Dense(10, activation='softmax')`.
- **Training Strategy:**
  - **Phase 1 (Feature Extraction):** Frozen base model, 8 epochs, `Adam(lr=1e-3)` — achieved **80.40%** validation accuracy (`val_loss: 0.5596`).
  - **Phase 2 (Fine-Tuning):** Top 30 layers unfrozen, 5 epochs, `Adam(lr=1e-5)`.

## 4. How to Run
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model and generate evaluation artifacts
python train.py

# 3. Run inference on a sample image
python predict.py --image sample_images/sample_3_bibimbap.jpg

```

*(Pass `--show` to `predict.py` to open the Matplotlib prediction window during the live demo.)*

## 5. Final Results

### Overall Model Performance

| Metric | Value |
| --- | --- |
| **Overall Test Accuracy** | **82.72%** (2,068 / 2,500 correct) |
| **Macro Precision** | **83.53%** (0.8353) |
| **Macro Recall** | **82.72%** (0.8272) |
| **Macro F1-Score** | **82.85%** (0.8285) |
| **Total Training Time** | **21m 30.5s** (1,290.51 seconds across 13 epochs on CPU) |
| **Model File Size** | **20.79 MB** (`food_mobilenetv2.h5`) |

### Per-Class Performance (`results/classification_report.csv`)

| Food Class | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| `apple_pie` | 69.57% | 64.00% | 66.67% | 250 |
| `baby_back_ribs` | 95.81% | 82.40% | 88.60% | 250 |
| `baklava` | 90.99% | 80.80% | 85.59% | 250 |
| `beef_carpaccio` | 88.16% | 80.40% | 84.10% | 250 |
| `beef_tartare` | 90.37% | 78.80% | 84.19% | 250 |
| `beet_salad` | 80.15% | 87.20% | 83.52% | 250 |
| `beignets` | 85.77% | 94.00% | 89.69% | 250 |
| `bibimbap` | 91.44% | 94.00% | 92.70% | 250 |
| `bread_pudding` | 60.97% | 75.60% | 67.50% | 250 |
| `breakfast_burrito` | 82.12% | 90.00% | 85.88% | 250 |
| **Macro Avg** | **83.53%** | **82.72%** | **82.85%** | **2,500** |

### Key Highlights

* **Top 2 Highest-Performing Classes:**
1. `bibimbap` — F1: **92.70%** (Precision: 91.44%, Recall: 94.00%, 235/250 correct).
2. `beignets` — F1: **89.69%** (Precision: 85.77%, Recall: 94.00%, 235/250 correct).


* **Top 2 Lowest-Performing / Most Confused Classes:**
1. `apple_pie` — F1: **66.67%** (most confused with `bread_pudding`: 56 misclassifications).
2. `bread_pudding` — F1: **67.50%** (frequently confused with `apple_pie` due to similar golden-brown baked textures).



## 6. Project Structure & Artifacts

* `train.py` — Full training, fine-tuning, and evaluation pipeline.
* `predict.py` — CLI inference script outputting top-3 predictions and saving annotated output.
* `requirements.txt` — Python package dependencies.
* `food_mobilenetv2.h5` — Saved trained model (20.79 MB).
* `results/` — Generated evaluation outputs:
* `accuracy_loss_curves.png`
* `confusion_matrix.png`
* `sample_predictions.png`
* `last_prediction.png`
* `classification_report.csv`


* `sample_images/` — Standalone test images for live demo (`sample_1_apple_pie.jpg`, `sample_2_baklava.jpg`, `sample_3_bibimbap.jpg`).
* `Report_CV024.pdf` — Concise 2-page project report.

## 7. Acknowledgments & AI Usage

* **Dataset:** Food-101 (Bossard et al., ETH Zurich) via TensorFlow Datasets.
* **Pre-trained Model:** MobileNetV2 (ImageNet weights) via TensorFlow/Keras.
* **AI Assistance:** AI coding tools were used to assist in code scaffolding, debugging, and documentation drafting. All training, evaluation, verification, and review were completed by the student.

```

```
