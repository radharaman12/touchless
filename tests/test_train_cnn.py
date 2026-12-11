"""Unit tests for Phase 5 CNN architecture and training pipeline."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import tensorflow as tf

from src.collect_data import GESTURE_CLASSES
from src.train_cnn import build_gesture_cnn, train_model


class TestTrainCNN(unittest.TestCase):
    def test_build_gesture_cnn_architecture(self) -> None:
        model = build_gesture_cnn()
        self.assertEqual(model.input_shape, (None, 128, 128, 3))
        self.assertEqual(model.output_shape, (None, 8))

        x = np.random.rand(2, 128, 128, 3).astype(np.float32)
        preds = model(x, training=False).numpy()
        self.assertEqual(preds.shape, (2, 8))
        np.testing.assert_allclose(preds.sum(axis=1), np.ones(2), atol=1e-5)

    def test_train_model_saves_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_dir = root / "dataset"
            for idx, cls in enumerate(GESTURE_CLASSES):
                cls_dir = dataset_dir / cls
                cls_dir.mkdir(parents=True)
                for sample_i in range(6):
                    img = np.full((128, 128, 3), (idx * 30) % 255, dtype=np.uint8)
                    cv2.imwrite(str(cls_dir / f"img_{sample_i:02d}.png"), img)

            model_path = root / "models" / "gesture_cnn.keras"
            _, history = train_model(
                dataset_dir=dataset_dir,
                model_path=model_path,
                epochs=1,
                batch_size=8,
            )
            self.assertIn("accuracy", history.history)
            self.assertTrue(model_path.exists())
            self.assertTrue((model_path.parent / "class_names.json").exists())

            reloaded = tf.keras.models.load_model(model_path)
            self.assertEqual(reloaded.output_shape, (None, 8))


if __name__ == "__main__":
    unittest.main()
