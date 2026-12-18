"""
COM404 - Project CV-024: Food Recognition with Transfer Learning
================================================================
Command-Line Inference Script (`predict.py`)

Loads the trained MobileNetV2 model (`food_mobilenetv2.h5`), preprocesses a
user-supplied image to 224x224, prints the Top-3 predicted food classes with
confidence percentages in the terminal, and saves an annotated visualization
to `results/last_prediction.png` (and optionally displays it with `--show`).

Example Usage:
    python predict.py --image sample_images/sample_1_apple_pie.jpg
    python predict.py --image sample_images/sample_2_baklava.jpg --show
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ==============================================================================
# Configuration (must match training class order from `train.py`)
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
IMG_SIZE = (224, 224)

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_DIR / "food_mobilenetv2.h5"
DEFAULT_OUTPUT_PATH = PROJECT_DIR / "results" / "last_prediction.png"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Classify a food image using the trained MobileNetV2 model."
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the input food image (JPG, PNG, etc.).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path to the saved Keras .h5 model (default: food_mobilenetv2.h5).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_PATH),
        help="Path to save the annotated output image (default: results/last_prediction.png).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the annotated prediction window interactively.",
    )
    return parser.parse_args()


def load_and_preprocess_image(image_path: Path):
    """
    Load an image from disk, convert to RGB, resize to 224x224, and apply
    MobileNetV2 preprocessing (scaling pixel values to [-1, 1]).

    Returns:
        original_img: PIL Image (RGB) for clean visual display.
        model_input: NumPy array of shape (1, 224, 224, 3), dtype float32.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    original_img = Image.open(image_path).convert("RGB")
    resized_img = original_img.resize(IMG_SIZE, Image.Resampling.BILINEAR)

    img_array = np.array(resized_img, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)
    model_input = preprocess_input(img_batch)
    return original_img, model_input


def save_annotated_prediction(
    original_img: Image.Image,
    top_predictions: list,
    output_path: Path,
    show_window: bool = False,
) -> None:
    """
    Render the input image with the Top-1 predicted class and confidence as the
    title (plus Top-3 breakdown in the footer), save to disk, and optionally show.
    """
    import matplotlib

    if not show_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)

    top1_label, top1_conf = top_predictions[0]
    formatted_top1 = top1_label.replace("_", " ").title()

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(original_img)
    ax.axis("off")

    ax.set_title(
        f"Predicted: {formatted_top1} ({top1_conf:.2f}%)",
        fontsize=15,
        fontweight="bold",
        color="darkgreen",
        pad=14,
    )

    # Add a concise Top-3 summary box below the image
    summary_lines = [
        f"Top-3:  "
        + "  |  ".join(
            f"{i + 1}. {lbl.replace('_', ' ').title()} ({conf:.1f}%)"
            for i, (lbl, conf) in enumerate(top_predictions)
        )
    ]
    fig.text(
        0.5,
        0.03,
        "\n".join(summary_lines),
        ha="center",
        fontsize=10.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f0f4f8", edgecolor="#cccccc"),
    )

    plt.tight_layout(rect=[0, 0.08, 1, 0.96])
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"\nSaved annotated prediction image -> {output_path}")

    if show_window:
        plt.show()
    plt.close(fig)


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    model_path = Path(args.model)
    output_path = Path(args.output)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python train.py` first."
        )

    # 1. Load trained model (compile=False speeds up inference loading)
    print(f"Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path, compile=False)

    # 2. Load and preprocess the target image
    original_img, model_input = load_and_preprocess_image(image_path)

    # 3. Run inference and extract Top-3 predictions
    probabilities = model.predict(model_input, verbose=0)[0]
    top3_indices = np.argsort(probabilities)[::-1][:3]
    top_predictions = [
        (CLASS_NAMES[idx], float(probabilities[idx] * 100.0))
        for idx in top3_indices
    ]

    # 4. Print formatted Top-3 predictions in the terminal
    print("\n" + "=" * 55)
    print(f"Inference Results for: {image_path.name}")
    print("=" * 55)
    for rank, (label, confidence) in enumerate(top_predictions, start=1):
        pretty_name = label.replace("_", " ").title()
        print(f"  {rank}. {pretty_name:<22s} : {confidence:6.2f}%")
    print("=" * 55)

    # 5. Save (and optionally display) annotated output image
    save_annotated_prediction(
        original_img=original_img,
        top_predictions=top_predictions,
        output_path=output_path,
        show_window=args.show,
    )


if __name__ == "__main__":
    main()
