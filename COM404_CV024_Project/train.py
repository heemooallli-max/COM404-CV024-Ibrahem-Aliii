"""
COM404 - Project CV-024: Food Recognition with Transfer Learning
================================================================
Training, Fine-Tuning, and Evaluation Script (MobileNetV2 on Food-101 Subset)

This script performs the full end-to-end machine learning workflow:
1. Downloads and filters the first 10 classes of Food-101 via TensorFlow Datasets.
2. Applies resizing (224x224), MobileNetV2 preprocessing, and data augmentation.
3. Builds a Transfer Learning classifier using ImageNet-pretrained MobileNetV2.
4. Trains in two phases:
   - Phase 1 (Feature Extraction): Frozen base, 8 epochs @ lr=1e-3.
   - Phase 2 (Fine-Tuning): Unfreeze top 30 base layers, 5 epochs @ lr=1e-5.
5. Saves the trained model (`food_mobilenetv2.h5`) and all evaluation artifacts
   (metrics CSV, learning curves, confusion matrix, sample predictions) in `results/`,
   plus 3 standalone test images in `sample_images/` for live demonstration.
"""

import os
import random
import time
from pathlib import Path

# Use non-interactive backend so plots save cleanly without blocking execution
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.optimizers import Adam


# ==============================================================================
# 1. Global Configuration & Hyperparameters
# ==============================================================================
CLASS_NAMES = [
    "apple_pie",
    "baby_back_ribs",
    "baklava",
    "beef_carpaccio",
    "beef_tartare",
    "beet_salad",
    "beignets",
    "bibimbap",
    "bread_pudding",
    "breakfast_burrito",
]
NUM_CLASSES = len(CLASS_NAMES)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# Two-phase training hyperparameters
HEAD_EPOCHS = 8
HEAD_LR = 1e-3

FINE_TUNE_EPOCHS = 5
FINE_TUNE_LR = 1e-5
UNFREEZE_TOP_LAYERS = 30

# Output paths
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "food_mobilenetv2.h5"
RESULTS_DIR = PROJECT_DIR / "results"
SAMPLE_IMAGES_DIR = PROJECT_DIR / "sample_images"


def set_reproducibility(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and TensorFlow for consistency."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ==============================================================================
# 2. Dataset Loading, Filtering, Preprocessing & Augmentation
# ==============================================================================
def build_augmentation_pipeline() -> tf.keras.Sequential:
    """Create a Keras data augmentation pipeline for training images."""
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=SEED),
            layers.RandomRotation(0.15, seed=SEED),
            layers.RandomZoom(0.15, seed=SEED),
        ],
        name="data_augmentation",
    )


def resize_image(image: tf.Tensor, label: tf.Tensor):
    """Resize raw image to 224x224 and keep uint8 precision for compact caching."""
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(tf.clip_by_value(image, 0.0, 255.0), tf.uint8)
    return image, label


def load_and_prepare_datasets():
    """
    Download Food-101 via tfds, filter to the first 10 classes
    (750 train and 250 test images per class), and build tf.data pipelines.

    Returns:
        train_ds: Shuffled, augmented, preprocessed, batched training dataset.
        test_ds: Preprocessed, batched test dataset (deterministic order).
        test_uint8_ds: Unbatched cached (uint8 image, label) test dataset for
                       visualization and saving demo sample images.
    """
    print("=" * 70)
    print("STEP 1: Loading Food-101 dataset via TensorFlow Datasets (tfds)...")
    print("=" * 70)

    # Food-101 provides 'train' (750/class) and 'validation' (250/class, used as test)
    (raw_train_ds, raw_test_ds), ds_info = tfds.load(
        "food101",
        split=["train", "validation"],
        as_supervised=True,
        with_info=True,
    )

    # Verify the dataset's first 10 classes match our required class list
    tfds_first_10 = ds_info.features["label"].names[:NUM_CLASSES]
    assert tfds_first_10 == CLASS_NAMES, (
        f"Class mismatch! Expected {CLASS_NAMES}, got {tfds_first_10}"
    )
    print(f"Verified first {NUM_CLASSES} classes: {CLASS_NAMES}")

    autotune = tf.data.AUTOTUNE
    data_augmentation = build_augmentation_pipeline()

    # Filter only labels 0..9, resize to 224x224 uint8, and cache in memory
    # so subsequent epochs do not re-scan all 101 classes from disk.
    train_uint8_ds = (
        raw_train_ds.filter(lambda image, label: label < NUM_CLASSES)
        .map(resize_image, num_parallel_calls=autotune)
        .cache()
    )

    test_uint8_ds = (
        raw_test_ds.filter(lambda image, label: label < NUM_CLASSES)
        .map(resize_image, num_parallel_calls=autotune)
        .cache()
    )

    # Materialize the filtered caches once and verify exact sample counts
    print("Filtering and caching the 10 selected classes (750 train / 250 test per class)...")
    train_count = sum(1 for _ in train_uint8_ds)
    test_count = sum(1 for _ in test_uint8_ds)
    print(f"Cached {train_count:,} training images and {test_count:,} test images.")

    # Apply augmentation (train only) and MobileNetV2 preprocessing ([-1, 1] scale)
    def prepare_train_batch(images, labels):
        images = tf.cast(images, tf.float32)
        images = data_augmentation(images, training=True)
        images = preprocess_input(images)
        return images, labels

    def prepare_eval_batch(images, labels):
        images = tf.cast(images, tf.float32)
        images = preprocess_input(images)
        return images, labels

    train_ds = (
        train_uint8_ds.shuffle(buffer_size=2000, seed=SEED, reshuffle_each_iteration=True)
        .batch(BATCH_SIZE)
        .map(prepare_train_batch, num_parallel_calls=autotune)
        .prefetch(autotune)
    )

    test_ds = (
        test_uint8_ds.batch(BATCH_SIZE)
        .map(prepare_eval_batch, num_parallel_calls=autotune)
        .prefetch(autotune)
    )

    return train_ds, test_ds, test_uint8_ds


# ==============================================================================
# 3. Model Construction (MobileNetV2 Transfer Learning)
# ==============================================================================
def build_transfer_model():
    """
    Construct the MobileNetV2 Transfer Learning architecture:
      Input (224, 224, 3) -> MobileNetV2 (frozen, ImageNet weights)
      -> GlobalAveragePooling2D -> Dropout(0.3) -> Dense(10, softmax)

    Returns:
        model: Full Keras Functional model.
        base_model: MobileNetV2 backbone (returned so top layers can be unfrozen).
    """
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    )
    # Phase 1: freeze all pretrained convolutional layers
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="input_image")
    # Passing training=False keeps MobileNetV2 BatchNorm statistics stable
    # both during feature extraction and fine-tuning.
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.3, name="head_dropout")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="food_classifier")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="Food_MobileNetV2")
    return model, base_model


# ==============================================================================
# 4. Training & Fine-Tuning
# ==============================================================================
def train_two_phase(model, base_model, train_ds, test_ds):
    """
    Execute the two-phase training schedule:
      - Phase 1: Train only the classification head for 8 epochs (lr=1e-3).
      - Phase 2: Unfreeze the top 30 layers of MobileNetV2 and fine-tune for
                 5 epochs (lr=1e-5).
    """
    print("\n" + "=" * 70)
    print(f"STEP 2: Phase 1 - Training Classification Head ({HEAD_EPOCHS} epochs, lr={HEAD_LR})")
    print("=" * 70)

    model.compile(
        optimizer=Adam(learning_rate=HEAD_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    history_phase1 = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=HEAD_EPOCHS,
    )

    print("\n" + "=" * 70)
    print(
        f"STEP 3: Phase 2 - Fine-Tuning Top {UNFREEZE_TOP_LAYERS} MobileNetV2 Layers "
        f"({FINE_TUNE_EPOCHS} epochs, lr={FINE_TUNE_LR})"
    )
    print("=" * 70)

    # Unfreeze the base model, then freeze everything except the top 30 layers
    base_model.trainable = True
    for layer in base_model.layers[:-UNFREEZE_TOP_LAYERS]:
        layer.trainable = False

    # Re-compile with a much lower learning rate to preserve pretrained features
    model.compile(
        optimizer=Adam(learning_rate=FINE_TUNE_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    total_epochs = HEAD_EPOCHS + FINE_TUNE_EPOCHS
    history_phase2 = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=total_epochs,
        initial_epoch=HEAD_EPOCHS,
    )

    return history_phase1, history_phase2


# ==============================================================================
# 5. Evaluation, Metrics & Visualization Outputs
# ==============================================================================
def plot_accuracy_loss_curves(history_p1, history_p2, output_path: Path) -> None:
    """Plot and save combined training vs. validation accuracy and loss curves."""
    acc = history_p1.history["accuracy"] + history_p2.history["accuracy"]
    val_acc = history_p1.history["val_accuracy"] + history_p2.history["val_accuracy"]
    loss = history_p1.history["loss"] + history_p2.history["loss"]
    val_loss = history_p1.history["val_loss"] + history_p2.history["val_loss"]

    epochs = range(1, len(acc) + 1)
    fine_tune_start = len(history_p1.history["accuracy"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Accuracy subplot
    axes[0].plot(epochs, acc, marker="o", linewidth=2, label="Training Accuracy")
    axes[0].plot(epochs, val_acc, marker="s", linewidth=2, label="Validation Accuracy")
    axes[0].axvline(
        x=fine_tune_start + 0.5,
        color="gray",
        linestyle="--",
        linewidth=1.5,
        label="Start Fine-Tuning",
    )
    axes[0].set_title("Training vs. Validation Accuracy", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(loc="lower right")

    # Loss subplot
    axes[1].plot(epochs, loss, marker="o", linewidth=2, label="Training Loss")
    axes[1].plot(epochs, val_loss, marker="s", linewidth=2, label="Validation Loss")
    axes[1].axvline(
        x=fine_tune_start + 0.5,
        color="gray",
        linestyle="--",
        linewidth=1.5,
        label="Start Fine-Tuning",
    )
    axes[1].set_title("Training vs. Validation Loss", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Sparse Categorical Cross-Entropy Loss")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(loc="upper right")

    fig.suptitle(
        "MobileNetV2 Transfer Learning on Food-101 (10 Classes)",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training curves -> {output_path}")


def plot_confusion_matrix(y_true, y_pred, class_names, output_path: Path) -> None:
    """Generate and save a high-resolution annotated confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    display_labels = [name.replace("_", " ").title() for name in class_names]

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=display_labels,
        yticklabels=display_labels,
        linewidths=0.5,
        cbar_kws={"label": "Number of Test Images"},
        ax=ax,
    )
    ax.set_title(
        "Confusion Matrix - Food-101 Test Set (10 Classes)",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Predicted Label", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=12, fontweight="bold")
    plt.xticks(rotation=40, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved confusion matrix -> {output_path}")


def plot_sample_predictions(
    test_images: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_probs: np.ndarray,
    class_names: list,
    output_path: Path,
) -> None:
    """
    Plot and save a 3x3 grid of test images showing True Label, Predicted Label,
    and Confidence %. Green titles indicate correct predictions; red indicates errors.
    """
    # Select 9 diverse samples (one each from the first 9 distinct classes if available)
    selected_indices = []
    for class_idx in range(9):
        matches = np.where(y_true == class_idx)[0]
        if len(matches) > 0:
            selected_indices.append(int(matches[0]))

    # Fallback in case fewer than 9 classes are found
    if len(selected_indices) < 9:
        selected_indices = list(range(min(9, len(y_true))))

    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    for ax, idx in zip(axes.flat, selected_indices):
        img = test_images[idx]
        true_name = class_names[y_true[idx]].replace("_", " ").title()
        pred_name = class_names[y_pred[idx]].replace("_", " ").title()
        confidence = float(np.max(y_pred_probs[idx]) * 100.0)
        is_correct = y_true[idx] == y_pred[idx]

        ax.imshow(img)
        ax.axis("off")
        ax.set_title(
            f"True: {true_name}\nPred: {pred_name} ({confidence:.1f}%)",
            fontsize=10.5,
            fontweight="bold",
            color="darkgreen" if is_correct else "crimson",
            pad=8,
        )

    fig.suptitle(
        "Sample Test Predictions (MobileNetV2 Transfer Learning)",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 3x3 sample predictions grid -> {output_path}")


def save_demo_sample_images(
    test_images: np.ndarray,
    y_true: np.ndarray,
    class_names: list,
    output_dir: Path,
    num_samples: int = 3,
) -> None:
    """
    Save 3 standalone test images from distinct classes into `sample_images/`
    so they are immediately ready for live CLI demo with `predict.py`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    # Pick 3 easily recognizable, visually distinct food classes
    preferred_classes = ["apple_pie", "baklava", "bibimbap"]
    saved_count = 0

    for class_name in preferred_classes:
        if saved_count >= num_samples:
            break
        class_idx = class_names.index(class_name)
        matches = np.where(y_true == class_idx)[0]
        if len(matches) > 0:
            # Pick a test sample (index 1 to differ from the 3x3 grid's index 0)
            sample_idx = int(matches[min(1, len(matches) - 1)])
            img_pil = Image.fromarray(test_images[sample_idx])
            file_path = output_dir / f"sample_{saved_count + 1}_{class_name}.jpg"
            img_pil.save(file_path, quality=95)
            print(f"Saved demo sample image -> {file_path}")
            saved_count += 1


def evaluate_and_export_results(model, test_ds, test_uint8_ds, history_p1, history_p2):
    """Run full test-set evaluation and generate all required reports and figures."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("STEP 4: Evaluating Model on Held-Out Test Set (2,500 images)...")
    print("=" * 70)

    # Collect raw uint8 images and true labels in deterministic order
    test_images_list = []
    y_true_list = []
    for image, label in test_uint8_ds:
        test_images_list.append(image.numpy())
        y_true_list.append(int(label.numpy()))

    test_images = np.stack(test_images_list, axis=0)
    y_true = np.array(y_true_list, dtype=np.int32)

    # Run batched model predictions on the preprocessed test dataset
    y_pred_probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Compute summary metrics
    test_acc = accuracy_score(y_true, y_pred)
    macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    print("\n" + "=" * 70)
    print("TEST SET EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Total Test Samples : {len(y_true)}")
    print(f"Test Accuracy      : {test_acc * 100:.2f}%")
    print(f"Macro Precision    : {macro_precision * 100:.2f}%")
    print(f"Macro Recall       : {macro_recall * 100:.2f}%")
    print(f"Macro F1-Score     : {macro_f1 * 100:.2f}%")
    print("=" * 70)

    # Save detailed per-class classification report to CSV
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).transpose()
    report_csv_path = RESULTS_DIR / "classification_report.csv"
    report_df.to_csv(report_csv_path, index=True)
    print(f"Saved classification report -> {report_csv_path}")

    # Generate and save all required charts
    plot_accuracy_loss_curves(
        history_p1, history_p2, RESULTS_DIR / "accuracy_loss_curves.png"
    )
    plot_confusion_matrix(
        y_true, y_pred, CLASS_NAMES, RESULTS_DIR / "confusion_matrix.png"
    )
    plot_sample_predictions(
        test_images,
        y_true,
        y_pred,
        y_pred_probs,
        CLASS_NAMES,
        RESULTS_DIR / "sample_predictions.png",
    )

    # Save 3 standalone sample images for live CLI demonstration
    save_demo_sample_images(test_images, y_true, CLASS_NAMES, SAMPLE_IMAGES_DIR, num_samples=3)


# ==============================================================================
# 6. Main Entry Point
# ==============================================================================
def main() -> None:
    set_reproducibility(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load and prepare dataset pipelines
    train_ds, test_ds, test_uint8_ds = load_and_prepare_datasets()

    # 2. Build MobileNetV2 transfer learning model
    model, base_model = build_transfer_model()

    # 3. Train classification head (Phase 1) and fine-tune top 30 layers (Phase 2)
    train_start_time = time.perf_counter()
    history_p1, history_p2 = train_two_phase(model, base_model, train_ds, test_ds)
    total_training_seconds = time.perf_counter() - train_start_time

    # 4. Save the trained model in HDF5 (.h5) format
    model.save(MODEL_PATH)
    model_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    mins, secs = divmod(total_training_seconds, 60)
    print(f"\nSaved trained model -> {MODEL_PATH} ({model_size_mb:.2f} MB)")
    print(
        f"Total Training Time -> {int(mins)}m {secs:.1f}s "
        f"({total_training_seconds:.2f} seconds)"
    )

    # 5. Evaluate on test set and export all metrics, plots, and demo images
    evaluate_and_export_results(model, test_ds, test_uint8_ds, history_p1, history_p2)

    print("\nAll training, evaluation, and export steps completed successfully!")


if __name__ == "__main__":
    main()
