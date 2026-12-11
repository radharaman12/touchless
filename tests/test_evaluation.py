"""Unit tests for Phase 8 model evaluation and benchmarking."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.collect_data import GESTURE_CLASSES
from src.evaluation import evaluate_model
from src.train_cnn import train_model


class TestEvaluation(unittest.TestCase):
    def test_evaluate_model_outputs_metrics_and_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_dir = root / "dataset"
            for idx, cls in enumerate(GESTURE_CLASSES):
                cls_dir = dataset_dir / cls
                cls_dir.mkdir(parents=True)
                for i in range(6):
                    img = np.full((128, 128, 3), (idx * 30) % 255, dtype=np.uint8)
                    cv2.imwrite(str(cls_dir / f"img_{i:02d}.png"), img)

            model_path = root / "models" / "gesture_cnn.keras"
            train_model(dataset_dir=dataset_dir, model_path=model_path, epochs=1, batch_size=8)

            cm_path = root / "models" / "cm.png"
            metrics_path = root / "models" / "metrics.json"
            rep = evaluate_model(
                model_path=model_path,
                dataset_dir=dataset_dir,
                cm_output_path=cm_path,
                metrics_output_path=metrics_path,
            )
            self.assertEqual(rep.num_test_samples, 8)
            self.assertEqual(rep.confusion_matrix.shape, (8, 8))
            self.assertGreaterEqual(rep.accuracy, 0.0)
            self.assertLessEqual(rep.accuracy, 1.0)
            self.assertGreater(rep.inference_fps, 0.0)
            self.assertTrue(cm_path.exists())
            self.assertTrue(metrics_path.exists())


if __name__ == "__main__":
    unittest.main()
