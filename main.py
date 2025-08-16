"""
Augment and preprocess the self-driving dataset (no training).
- Plot original steering distribution.
- Skip augmentation if outputs already exist.
- If not skipped: split train/val, copy originals (optional), and augment TRAIN only.
- Then: load augmented CSVs and apply NVIDIA preprocessing in memory.
"""

import os
from io_utils import ensure_dirs, load_dataframe, load_images_and_labels
from rng_utils import set_seeds
from plottitng import plot_steering_histogram, plot_training_loss
from augmentation import (
    is_augmentation_present,
    augment_dataset,
    TRAIN_CSV_NAME,
    VAL_CSV_NAME
)
from preprocess import preprocess_nvidia_batch
from training import build_nvidia_model, train_model, save_model

# =================== Config ===================
CSV_PATH     = r"data/driving_log.csv"
IMG_ROOT     = r"data/IMG"
OUT_DIR      = r"data/augmented"
OUT_IMG_DIR  = os.path.join(OUT_DIR, "IMG")

COLUMNS      = ["center","left","right","steering","throttle","brake","speed"]

VAL_SPLIT    = 0.2
RAND_SEED    = 42

PROBS = {'flip': 0.50, 'brightness': 0.50, 'zoom': 0.30, 'pan': 0.50, 'rotate': 0.30}
RANGES = {
    'brightness_range': (0.6, 1.4),
    'zoom_range'      : (0.90, 1.10),
    'pan_x_frac'      : (0.02, 0.08),
    'pan_y_frac'      : (0.01, 0.04),
    'rot_deg'         : (1.0, 5.0),
}
AUG_MULTIPLIER = 1.0
COPY_ORIGINALS = True
# ==============================================

def main() -> None:
    ensure_dirs(OUT_DIR, OUT_IMG_DIR)
    set_seeds(RAND_SEED)

    # 1) Load raw dataset and plot original steering distribution
    df = load_dataframe(
        CSV_PATH,
        columns=COLUMNS,
        dtype_map={"steering": "float32"},
        strip_cols=["center", "left", "right"],
    )
    plot_steering_histogram(df, OUT_DIR, bins=50, show=True)

    # 2) Augment if necessary
    if not is_augmentation_present(OUT_DIR, OUT_IMG_DIR):
        train_x, val_x, train_y, val_y = augment_dataset(
            df=df,
            img_root=IMG_ROOT,
            out_dir=OUT_DIR,
            out_img_dir=OUT_IMG_DIR,
            probs=PROBS,
            ranges=RANGES,
            aug_multiplier=AUG_MULTIPLIER,
            copy_originals=COPY_ORIGINALS,
            val_split=VAL_SPLIT,
            rand_seed=RAND_SEED,
            columns=COLUMNS,
        )
        print(f"Augmentation done. Train={len(train_x)} | Val={len(val_x)}")
    else:
        print("Augmentation already present — skipping.")
    
    # 3) Load augmented CSVs
    train_csv_path = os.path.join(OUT_DIR, TRAIN_CSV_NAME)
    val_csv_path   = os.path.join(OUT_DIR, VAL_CSV_NAME)

    X_train_rgb, y_train = load_images_and_labels(train_csv_path)
    X_val_rgb, y_val = load_images_and_labels(val_csv_path)

    # 4) Preprocess images using NVIDIA pipeline
    X_train_pre, y_train = preprocess_nvidia_batch(X_train_rgb, y_train)
    X_val_pre, y_val = preprocess_nvidia_batch(X_val_rgb, y_val)

    print(f"Preprocessing complete: Train={X_train_pre.shape}, Val={X_val_pre.shape}")

    # 5) Train model
    model = build_nvidia_model(input_shape=X_train_pre.shape[1:], learning_rate=1e-4)
    history = train_model(
        model,
        X_train_pre, y_train,
        X_val_pre, y_val,
        batch_size=64,
        epochs=5,
        out_dir="model_output"
    )

    # 6) Evaluate and save model
    plot_training_loss(history, out_dir="model_output")
    save_model(model, out_dir="model_output")


if __name__ == "__main__":
    main()