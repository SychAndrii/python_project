"""
I/O helpers for image loading/saving and path management.
"""

import os
import cv2
import pandas as pd
import numpy as np

def load_images_and_labels(
    csv_path,
    img_col_index: int = 0,
    label_col_index: int = 3,
    zero_threshold: float = 0.0,   # ignored when <= 0
    zero_keep_prob: float = 1.0,   # keep 100%
    seed: int = 42
):
    import os, cv2, numpy as np, pandas as pd

    df = pd.read_csv(csv_path, header=None, encoding="utf-8-sig")
    df[label_col_index] = df[label_col_index].astype(float)

    raw_paths = (
        df[img_col_index]
        .astype(str)
        .str.replace("\ufeff", "", regex=False)  # strip BOM if present
        .str.strip()
        .str.replace("\\", "/", regex=False)
    )
    df["_abs_path"] = raw_paths.apply(os.path.abspath)

    # ----- NO BALANCING: if keep_prob >= 1 or threshold <= 0, skip filtering -----
    if zero_keep_prob >= 1.0 or zero_threshold <= 0.0:
        df_used = df
    else:
        straight_mask = df[label_col_index].abs() <= zero_threshold
        df_straight = df[straight_mask]
        df_nonstraight = df[~straight_mask]
        df_straight = df_straight.sample(frac=zero_keep_prob, random_state=seed) if not df_straight.empty else df_straight
        df_used = pd.concat([df_nonstraight, df_straight], ignore_index=True)

    # Shuffle for good measure
    df_used = df_used.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    images, labels = [], []
    for idx, row in df_used.iterrows():
        p = row["_abs_path"]
        if not os.path.exists(p):
            print(f"[warn] !exists: {p}")
            continue
        img_bgr = cv2.imread(p)
        if img_bgr is None:
            print(f"[warn] OpenCV failed: {p}")
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        images.append(img_rgb)
        labels.append(float(row[label_col_index]))

    print(f"[info] Loaded {len(images)} images, {len(labels)} labels (no straight-image drop).")
    return images, np.array(labels, dtype=np.float32)

def ensure_dirs(*paths) -> None:
    """
    Create all directories passed in `paths` if they don't exist.

    Parameters
    ----------
    *paths : str
        One or more directory paths. None/empty values are ignored.
    """
    for p in paths:
        if p:
            os.makedirs(p, exist_ok=True)

def load_dataframe(csv_path,
                   columns = None,
                   dtype_map = None,
                   strip_cols = None,
                   engine = "python"):
    """
    Generic CSV loader with optional column naming, dtype coercion,
    and whitespace stripping for string/path columns.

    Parameters
    ----------
    csv_path : str
        Path to the CSV file.
    columns : list[str], optional
        Column names to assign when the CSV has no header.
    dtype_map : dict[str, str], optional
        Mapping of column -> dtype for df.astype (e.g., {"steering": "float32"}).
    strip_cols : sequence[str], optional
        Columns whose string values should be stripped of leading/trailing whitespace.
    engine : str
        Pandas CSV engine (default "python" is robust for mixed paths).

    Returns
    -------
    pd.DataFrame
        Loaded and optionally cleaned dataframe.
    """
    df = pd.read_csv(csv_path, names=columns, engine=engine)

    if strip_cols:
        for col in strip_cols:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip()

    if dtype_map:
        for col, dt in dtype_map.items():
            if col in df.columns:
                df[col] = df[col].astype(dt)

    return df

def read_rgb(path, img_root = None):
    """
    Read an image from disk and return it as an RGB uint8 array.

    If `path` is not readable and `img_root` is provided, attempts to read from
    `os.path.join(img_root, os.path.basename(path))`.

    Parameters
    ----------
    path : str
        Absolute or relative path to the image.
    img_root : str | None
        Optional fallback directory containing images.

    Returns
    -------
    np.ndarray
        Image in RGB color space, dtype=uint8, shape (H, W, 3).

    Raises
    ------
    FileNotFoundError
        If the image cannot be read from either location.
    """
    img_bgr = cv2.imread(path)
    if img_bgr is None and img_root is not None:
        alt = os.path.join(img_root, os.path.basename(path))
        img_bgr = cv2.imread(alt)
        path = alt
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

def save_rgb(img_rgb, out_path):
    """
    Save an RGB image to disk as BGR (OpenCV convention).

    Parameters
    ----------
    img_rgb : np.ndarray
        Image in RGB color space (uint8).
    out_path : str
        Destination file path (extension determines format).
    """
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, img_bgr)

def make_rel_outname(stem, suffix):
    """
    Build an augmented filename by inserting a suffix before the extension.

    Parameters
    ----------
    stem : str
        Original filename (e.g., 'center_...jpg').
    suffix : str
        Suffix to append (e.g., '00001' or a timestamp).

    Returns
    -------
    str
        Filename like 'center_..._aug00001.jpg'.
    """
    base, ext = os.path.splitext(stem)
    return f"{base}_aug{suffix}{ext}"

def copy_if_needed(src_path, out_img_dir, img_root, copy_originals):
    """
    Optionally copy an original image into the output IMG directory.

    Parameters
    ----------
    src_path : str
        Source path from the CSV.
    out_img_dir : str
        Directory where images should live for the augmented dataset.
    img_root : str
        Fallback root for reading originals if `src_path` is not directly readable.
    copy_originals : bool
        If True, copy the original image into `out_img_dir` (idempotent).

    Returns
    -------
    str
        Absolute destination path to use in CSV rows.
    """
    filename = os.path.basename(src_path)
    dst_path = os.path.join(out_img_dir, filename)
    if copy_originals and os.path.abspath(src_path) != os.path.abspath(dst_path):
        if not os.path.exists(dst_path):
            img = read_rgb(src_path, img_root=img_root)
            save_rgb(img, dst_path)
    return dst_path