"""Phase 8: Model evaluation (accuracy, precision, recall, F1, confusion matrix, latency, FPS)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import tensorflow as tf

from src.gesture_recognition import load_class_names
from src.preprocessing import load_dataset_arrays, split_custom_dataset


@dataclass
class EvaluationReport:
    num_test_samples: int
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    mean_latency_ms: float
    p95_latency_ms: float
    inference_fps: float
    confusion_matrix: np.ndarray
    classification_report_text: str


def benchmark_single_frame_latency(
    model: tf.keras.Model,
    samples: np.ndarray,
    max_runs: int = 100,
) -> tuple[float, float, float]:
    """Measure single-image CNN forward-pass latency (ms) and throughput (FPS)."""
    if len(samples) == 0:
        return 0.0, 0.0, 0.0

    # Warm up TF graph/kernel execution before timing.
    _ = model(samples[:1], training=False)

    latencies_ms: list[float] = []
    n = min(len(samples), max_runs)
    for i in range(n):
        batch = samples[i : i + 1]
        t0 = time.perf_counter()
        _ = model(batch, training=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0
    return mean_ms, p95_ms, fps


def save_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: tuple[str, ...],
    output_path: Path,
) -> None:
    """Save a labeled confusion matrix heatmap PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Gesture CNN Test Confusion Matrix")

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color=color)

    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def evaluate_model(
    model_path: Path = Path("models/gesture_cnn.keras"),
    dataset_dir: Path = Path("dataset"),
    cm_output_path: Path | None = Path("models/confusion_matrix.png"),
    metrics_output_path: Path | None = Path("models/eval_metrics.json"),
    batch_size: int = 32,
) -> EvaluationReport:
    """Evaluate a saved gesture CNN on the held-out chronological test split."""
    _, _, test_records = split_custom_dataset(dataset_dir)
    if not test_records:
        raise ValueError(f"No test samples found in {dataset_dir}.")

    x_test, y_test = load_dataset_arrays(test_records)
    model = tf.keras.models.load_model(model_path)
    class_names = load_class_names(model_path)

    probs = model.predict(x_test, batch_size=batch_size, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    labels = list(range(len(class_names)))
    acc = float(accuracy_score(y_test, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=labels, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    report_txt = classification_report(
        y_test, y_pred, labels=labels, target_names=list(class_names), digits=4, zero_division=0
    )
    mean_ms, p95_ms, fps = benchmark_single_frame_latency(model, x_test)

    if cm_output_path is not None:
        save_confusion_matrix_plot(cm, class_names, cm_output_path)

    if metrics_output_path is not None:
        metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "num_test_samples": int(len(y_test)),
            "accuracy": acc,
            "macro_precision": float(prec),
            "macro_recall": float(rec),
            "macro_f1": float(f1),
            "mean_latency_ms": mean_ms,
            "p95_latency_ms": p95_ms,
            "inference_fps": fps,
            "class_names": list(class_names),
            "confusion_matrix": cm.tolist(),
        }
        metrics_output_path.write_text(json.dumps(payload, indent=2))

    return EvaluationReport(
        num_test_samples=len(y_test),
        accuracy=acc,
        macro_precision=float(prec),
        macro_recall=float(rec),
        macro_f1=float(f1),
        mean_latency_ms=mean_ms,
        p95_latency_ms=p95_ms,
        inference_fps=fps,
        confusion_matrix=cm,
        classification_report_text=report_txt,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8: Evaluate Gesture CNN.")
    parser.add_argument("--model-path", type=Path, default=Path("models/gesture_cnn.keras"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--cm-path", type=Path, default=Path("models/confusion_matrix.png"))
    parser.add_argument("--metrics-path", type=Path, default=Path("models/eval_metrics.json"))
    args = parser.parse_args()

    rep = evaluate_model(
        model_path=args.model_path,
        dataset_dir=args.dataset_dir,
        cm_output_path=args.cm_path,
        metrics_output_path=args.metrics_path,
    )
    print(f"Test Samples    : {rep.num_test_samples}")
    print(f"Accuracy        : {rep.accuracy:.4f}")
    print(f"Macro Precision : {rep.macro_precision:.4f}")
    print(f"Macro Recall    : {rep.macro_recall:.4f}")
    print(f"Macro F1-score  : {rep.macro_f1:.4f}")
    print(f"Latency (mean)  : {rep.mean_latency_ms:.2f} ms (p95: {rep.p95_latency_ms:.2f} ms)")
    print(f"CNN Throughput  : {rep.inference_fps:.1f} FPS\n")
    print("Per-Class Report:\n" + rep.classification_report_text)
    print("Confusion Matrix:\n", rep.confusion_matrix)


if __name__ == "__main__":
    main()
