"""Image preprocessing, chronological splitting, and Keras augmentation."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import tensorflow as tf

from src.collect_data import GESTURE_CLASSES, IMAGE_EXTS

DEFAULT_IMAGE_SIZE = (128, 128)


def preprocess_roi(
    image: np.ndarray,
    target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    is_bgr: bool = True,
) -> np.ndarray:
    """Resize an ROI image to 128x128 RGB float32 normalized to [0, 1]."""
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB if is_bgr else cv2.COLOR_RGBA2RGB)
    elif is_bgr:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        rgb = image

    resized = cv2.resize(rgb, target_size, interpolation=cv2.INTER_AREA)
    return (resized.astype(np.float32) / 255.0).clip(0.0, 1.0)


def split_custom_dataset(
    dataset_dir: Path,
    classes: Sequence[str] = GESTURE_CLASSES,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Split dataset/<class> files chronologically per class to avoid frame leakage."""
    train, val, test = [], [], []
    for idx, cls in enumerate(classes):
        cls_dir = dataset_dir / cls
        if not cls_dir.exists():
            continue
        files = sorted(
            p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        n = len(files)
        if n == 0:
            continue
        n_train = max(1, int(n * train_ratio)) if n >= 3 else n
        n_val = max(1, int(n * val_ratio)) if n >= 3 else 0
        if n >= 3 and n_train + n_val >= n:
            n_val = max(1, n - n_train - 1)
            n_train = n - n_val - 1

        train.extend((p, idx) for p in files[:n_train])
        val.extend((p, idx) for p in files[n_train : n_train + n_val])
        test.extend((p, idx) for p in files[n_train + n_val :])

    return train, val, test


def load_dataset_arrays(
    samples: Sequence[tuple[Path, int]],
    target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Load (path, label) pairs into preprocessed float32 RGB arrays."""
    if not samples:
        return (
            np.empty((0, target_size[1], target_size[0], 3), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
        )
    images = []
    labels = []
    for path, label in samples:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {path}")
        images.append(preprocess_roi(img, target_size=target_size, is_bgr=True))
        labels.append(label)
    return np.stack(images, axis=0), np.asarray(labels, dtype=np.int32)


def build_augmentation_layer() -> tf.keras.Sequential:
    """Keras geometric and photometric augmentation for [0, 1] RGB 128x128 images."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.12),
            tf.keras.layers.RandomTranslation(0.14, 0.14),
            tf.keras.layers.RandomZoom((-0.18, 0.12)),
            tf.keras.layers.RandomContrast(0.30),
            tf.keras.layers.RandomBrightness(0.22, value_range=(0.0, 1.0)),
            tf.keras.layers.GaussianNoise(0.02),
        ],
        name="hand_augmentation",
    )


def _random_cutout(images: tf.Tensor, min_frac: float = 0.15, max_frac: float = 0.28) -> tf.Tensor:
    """Mask one small random patch per batch to reduce background memorization."""
    shape = tf.shape(images)
    batch_size, h, w = shape[0], shape[1], shape[2]

    apply_mask = tf.random.uniform(()) < 0.5
    if not apply_mask:
        return images

    min_bh = tf.maximum(1, tf.cast(tf.cast(h, tf.float32) * min_frac, tf.int32))
    max_bh = tf.maximum(min_bh + 1, tf.cast(tf.cast(h, tf.float32) * max_frac, tf.int32))
    min_bw = tf.maximum(1, tf.cast(tf.cast(w, tf.float32) * min_frac, tf.int32))
    max_bw = tf.maximum(min_bw + 1, tf.cast(tf.cast(w, tf.float32) * max_frac, tf.int32))

    box_h = tf.random.uniform((), min_bh, max_bh, dtype=tf.int32)
    box_w = tf.random.uniform((), min_bw, max_bw, dtype=tf.int32)
    y0 = tf.random.uniform((), 0, tf.maximum(1, h - box_h), dtype=tf.int32)
    x0 = tf.random.uniform((), 0, tf.maximum(1, w - box_w), dtype=tf.int32)

    yy = tf.range(h)[:, None]
    xx = tf.range(w)[None, :]
    in_box = (yy >= y0) & (yy < y0 + box_h) & (xx >= x0) & (xx < x0 + box_w)
    keep = tf.cast(~in_box, images.dtype)[None, :, :, None]
    fill = tf.random.uniform((batch_size, 1, 1, 3), 0.0, 1.0, dtype=images.dtype)
    return images * keep + fill * (1.0 - keep)


def _augment_batch(aug_layer: tf.keras.Sequential, images: tf.Tensor, labels: tf.Tensor):
    x = aug_layer(images, training=True)
    x = tf.image.random_hue(x, max_delta=0.06)
    x = tf.image.random_saturation(x, lower=0.70, upper=1.40)
    x = _random_cutout(x)
    return tf.clip_by_value(x, 0.0, 1.0), labels


def compute_class_weights(
    labels: np.ndarray, num_classes: int = len(GESTURE_CLASSES)
) -> dict[int, float]:
    """Compute balanced inverse-frequency class weights."""
    counts = np.bincount(labels, minlength=num_classes)
    total = int(counts.sum())
    present = int((counts > 0).sum())
    if total == 0 or present == 0:
        return {}
    return {
        i: float(total / (present * counts[i]))
        for i in range(num_classes)
        if counts[i] > 0
    }


def build_tf_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 32,
    shuffle: bool = False,
    augment: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """Create a batched tf.data.Dataset with optional shuffling and augmentation."""
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=max(len(images), 1), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    if augment:
        aug_layer = build_augmentation_layer()
        ds = ds.map(
            lambda x, y: _augment_batch(aug_layer, x, y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return ds.prefetch(tf.data.AUTOTUNE)
