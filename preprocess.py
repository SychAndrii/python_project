"""
NVIDIA-style preprocessing (fixed pipeline):
- Crop road area (rows 60:135 for Udacity sim frames).
- Convert RGB -> YUV.
- Resize to 66x200 (H,W).
- Optional Gaussian blur (ksize=3 by default).
- Normalize to [-1, 1] with (x - 128) / 128.

Returns float32 tensors ready for the NVIDIA model.
"""

from typing import Tuple
import numpy as np
import cv2

# Defaults matching Figure 6 and NVIDIA input
CROP_TOP = 60
CROP_BOTTOM = 25
TARGET_HW = (66, 200)  # (H, W)

def preprocess_nvidia(img_rgb,
                      crop_top = CROP_TOP,
                      crop_bottom = CROP_BOTTOM,
                      blur_ksize = 3):
    """
    Apply NVIDIA preprocessing to a single RGB image.

    Parameters
    ----------
    img_rgb : np.ndarray
        RGB uint8 image of shape (H, W, 3).
    crop_top : int
        Pixels cropped from the top (default 60).
    crop_bottom : int
        Pixels cropped from the bottom (default 25).
    blur_ksize : int
        Gaussian kernel size; if <=1, no blur. 3 is a mild, safe default.

    Returns
    -------
    np.ndarray
        Preprocessed image (float32), shape (66, 200, 3), range [-1, 1].
    """
    # 1) crop road area
    h = img_rgb.shape[0]
    x = img_rgb[crop_top: h - crop_bottom, :, :]

    # 2) RGB -> YUV
    x = cv2.cvtColor(x, cv2.COLOR_RGB2YUV)

    # 3) resize to (66, 200)
    x = cv2.resize(x, (TARGET_HW[1], TARGET_HW[0]))

    # 4) optional Gaussian blur
    if blur_ksize and blur_ksize > 1:
        k = (blur_ksize // 2) * 2 + 1  # ensure odd
        x = cv2.GaussianBlur(x, (k, k), sigmaX=0.0)

    # 5) NVIDIA normalization to [-1, 1]
    x = x.astype(np.float32)
    x = (x - 128.0) / 128.0
    return x


def preprocess_nvidia_batch(imgs_rgb,
                            labels = None,
                            crop_top = CROP_TOP,
                            crop_bottom = CROP_BOTTOM,
                            blur_ksize = 3):
    processed = []
    kept_labels = []

    for i, img in enumerate(imgs_rgb):
        if img is None or img.size == 0:
            print(f"[warn] Empty image at index {i}")
            continue
        try:
            processed_img = preprocess_nvidia(img, crop_top, crop_bottom, blur_ksize)
            processed.append(processed_img)
            if labels is not None:
                kept_labels.append(labels[i])
        except Exception as e:
            print(f"[warn] Error at index {i}: {e}")
            continue

    if labels is not None:
        return np.stack(processed, axis=0), np.array(kept_labels, dtype=np.float32)
    else:
        return np.stack(processed, axis=0), None