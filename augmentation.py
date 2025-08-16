"""
Small set of helpers to keep main.py minimal:
- ensure_dirs
- is_augmentation_present
- load_dataframe
- plot_steering_histogram
- augment_dataset
"""

import os
from typing import List, Tuple, Optional
import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import train_test_split

from rng_utils import maybe
from io_utils import read_rgb, save_rgb, make_rel_outname, copy_if_needed

TRAIN_CSV_NAME = "driving_log_train.csv"
VAL_CSV_NAME   = "driving_log_val.csv"

def crop_and_resize(img,
                    out_hw = (66, 200),
                    top_frac = 0.35,
                    bot_frac = 0.10):
    """
    Crop sky/hood and resize to a target (H, W).

    Parameters
    ----------
    img : np.ndarray
        RGB uint8 image.
    out_hw : (int, int)
        Output size as (H, W).
    top_frac : float
        Fraction of height to crop from the top.
    bot_frac : float
        Fraction of height to crop from the bottom.

    Returns
    -------
    np.ndarray
        Cropped and resized RGB image (uint8).
    """
    h, w = img.shape[:2]
    top = int(h * top_frac)
    bot = int(h * bot_frac)
    img = img[top:h - bot, :, :]
    img = cv2.resize(img, (out_hw[1], out_hw[0]))
    return img

def flip(img, angle):
    """
    Horizontally flip an image and negate its steering angle.

    Parameters
    ----------
    img : np.ndarray
        RGB uint8 image.
    angle : float
        Original steering angle.

    Returns
    -------
    (np.ndarray, float)
        Flipped image and negated steering angle.
    """
    return cv2.flip(img, 1), -angle

def zoom(img,
         z = None,
         zoom_range = (0.90, 1.10)):
    """
    Apply isotropic zoom using an affine transform.

    Parameters
    ----------
    img : np.ndarray
        RGB uint8 image.
    z : float | None
        Zoom factor; if None, sampled from `zoom_range`.
    zoom_range : (float, float)
        Range to sample zoom factor from when `z` is None.

    Returns
    -------
    np.ndarray
        Zoomed RGB image (borders replicated).
    """
    if z is None:
        z = np.random.uniform(*zoom_range)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, z)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

def pan(img,
        dx = None,
        dy = None,
        pan_x_frac = (0.02, 0.08),
        pan_y_frac = (0.01, 0.04)):
    """
    Translate the image horizontally and vertically by random pixel offsets.

    Parameters
    ----------
    img : np.ndarray
        RGB uint8 image.
    dx : int | None
        Horizontal shift in pixels; if None, sampled from ±(fraction * width).
    dy : int | None
        Vertical shift in pixels; if None, sampled from ±(fraction * height).
    pan_x_frac : (float, float)
        Range of fractions of width to define the max |dx|.
    pan_y_frac : (float, float)
        Range of fractions of height to define the max |dy|.

    Returns
    -------
    np.ndarray
        Translated RGB image (borders replicated).
    """
    h, w = img.shape[:2]
    if dx is None:
        max_dx = int(np.random.uniform(*pan_x_frac) * w)
        dx = np.random.randint(-max_dx, max_dx + 1)
    if dy is None:
        max_dy = int(np.random.uniform(*pan_y_frac) * h)
        dy = np.random.randint(-max_dy, max_dy + 1)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

def rotate(img,
           deg = None,
           rot_deg = (1.0, 5.0)):
    """
    Rotate the image by a small random angle around its center.

    Parameters
    ----------
    img : np.ndarray
        RGB uint8 image.
    deg : float | None
        Degrees to rotate; if None, sampled uniformly from ±`rot_deg`.
    rot_deg : (float, float)
        Range of absolute degrees to sample from when `deg` is None.

    Returns
    -------
    np.ndarray
        Rotated RGB image (borders replicated).
    """
    if deg is None:
        deg = np.random.uniform(*rot_deg) * np.random.choice([-1, 1])
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

def augment_once(img,
                 angle,
                 probs = None,
                 ranges = None):
    """
    Apply a random subset of transforms with random magnitudes.

    Only horizontal flip changes the steering label (negates it).
    Other transforms modify pixels only.

    Parameters
    ----------
    img : np.ndarray
        RGB uint8 input image.
    angle : float
        Steering angle associated with `img`.
    probs : dict
        Probabilities for each transform key in [0,1]:
        {'flip','brightness','zoom','pan','rotate'}.
    ranges : dict
        Magnitude ranges per transform:
        {
          'brightness_range': (0.6, 1.4),
          'zoom_range'      : (0.90, 1.10),
          'pan_x_frac'      : (0.02, 0.08),
          'pan_y_frac'      : (0.01, 0.04),
          'rot_deg'         : (1.0, 5.0),
        }

    Returns
    -------
    (np.ndarray, float)
        Augmented image and (possibly updated) steering angle.
    """
    if probs is None:
        probs = {'flip': 0.5, 'brightness': 0.5, 'zoom': 0.3, 'pan': 0.5, 'rotate': 0.3}
    if ranges is None:
        ranges = {
            'brightness_range': (0.6, 1.4),
            'zoom_range'      : (0.90, 1.10),
            'pan_x_frac'      : (0.02, 0.08),
            'pan_y_frac'      : (0.01, 0.04),
            'rot_deg'         : (1.0, 5.0),
        }

    if maybe(probs.get('flip', 0.0)):
        img, angle = flip(img, angle)
    if maybe(probs.get('zoom', 0.0)):
        img = zoom(img, z=None, zoom_range=ranges['zoom_range'])
    if maybe(probs.get('pan', 0.0)):
        img = pan(img, pan_x_frac=ranges['pan_x_frac'], pan_y_frac=ranges['pan_y_frac'])
    if maybe(probs.get('rotate', 0.0)):  # <-- fixed extra quote here
        img = rotate(img, deg=None, rot_deg=ranges['rot_deg'])
    return img, angle

def is_augmentation_present(out_dir, out_img_dir):
    """
    Return True if augmented CSVs exist and image folder is non-empty.

    Parameters
    ----------
    out_dir : str
        Output directory where CSVs should be written.
    out_img_dir : str
        Output image directory for augmented/copied images.

    Returns
    -------
    bool
        True if both CSVs exist and at least one file exists inside out_img_dir.
    """
    train_csv = os.path.join(out_dir, TRAIN_CSV_NAME)
    val_csv   = os.path.join(out_dir, VAL_CSV_NAME)
    return (
        os.path.isfile(train_csv)
        and os.path.isfile(val_csv)
        and os.path.isdir(out_img_dir)
        and any(os.scandir(out_img_dir))
    )

def augment_dataset(df,
                    img_root,
                    out_dir,
                    out_img_dir,
                    probs,
                    ranges,
                    aug_multiplier = 1.0,
                    copy_originals = True,
                    val_split = 0.2,
                    rand_seed = 42,
                    columns = None
                    ):

    if columns is None:
        columns = ["center", "left", "right", "steering", "throttle", "brake", "speed"]

    train_df, val_df = train_test_split(df, test_size=val_split, shuffle=True, random_state=rand_seed)

    train_paths: List[str] = []
    train_angles: List[float] = []
    val_paths: List[str] = []
    val_angles: List[float] = []

    val_rows = []
    for _, row in val_df.iterrows():
        c = row["center"]
        c_out = copy_if_needed(c, out_img_dir, img_root, copy_originals)
        c_out = os.path.abspath(c_out).replace("\\", "/")

        if not os.path.exists(c_out):
            print(f"[warn] Skipping val image that doesn't exist: {c_out}")
            continue

        val_rows.append([c_out, "", "", row["steering"], row.get("throttle", 0), row.get("brake", 0), row.get("speed", 0)])
        val_paths.append(c_out)
        val_angles.append(float(row["steering"]))

    train_rows = []
    for _, row in train_df.iterrows():
        c = row["center"]
        c_out = copy_if_needed(c, out_img_dir, img_root, copy_originals)
        c_out = os.path.abspath(c_out).replace("\\", "/")

        if not os.path.exists(c_out):
            print(f"[warn] Skipping train image that doesn't exist: {c_out}")
            continue

        train_rows.append([c_out, "", "", row["steering"], row.get("throttle", 0), row.get("brake", 0), row.get("speed", 0)])
        train_paths.append(c_out)
        train_angles.append(float(row["steering"]))

    aug_counter = 0
    for _, row in train_df.iterrows():
        c = row["center"]
        angle = float(row["steering"])
        n_variants = np.random.poisson(lam=aug_multiplier) if aug_multiplier > 0 else 0
        if n_variants == 0:
            continue

        try:
            img = read_rgb(c, img_root=img_root)
        except FileNotFoundError as e:
            print(f"[warn] Skipping missing base image for augmentation: {c}")
            continue

        base = crop_and_resize(img)

        for _ in range(n_variants):
            aug_img, aug_angle = augment_once(base.copy(), angle, probs=probs, ranges=ranges)

            in_name = os.path.basename(c)
            suffix = f"{aug_counter:05d}"
            out_name = make_rel_outname(in_name, suffix)
            out_path = os.path.join(out_img_dir, out_name)
            save_rgb(aug_img, out_path)

            out_path = os.path.abspath(out_path).replace("\\", "/")
            train_rows.append([out_path, "", "", aug_angle, row.get("throttle", 0), row.get("brake", 0), row.get("speed", 0)])
            train_paths.append(out_path)
            train_angles.append(float(aug_angle))
            aug_counter += 1

    train_csv_path = os.path.join(out_dir, TRAIN_CSV_NAME)
    val_csv_path = os.path.join(out_dir, VAL_CSV_NAME)

    pd.DataFrame(train_rows, columns=columns).to_csv(train_csv_path, header=False, index=False)
    pd.DataFrame(val_rows, columns=columns).to_csv(val_csv_path, header=False, index=False)

    print(f"Validation CSV written: {val_csv_path} (rows={len(val_rows)})")
    print(f"Train CSV written: {train_csv_path} (rows={len(train_rows)}; augmented={aug_counter})")

    return train_paths, val_paths, train_angles, val_angles