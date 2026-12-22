"""GUI model and chart smoke tests without desktop display or saved models.

    python -m unittest tests.gui_smoke_test -v
"""
import unittest

import numpy as np

from gui.core import LABELS, CHANNELS, MODEL_META, MODEL_ORDER, validation_metrics
from gui.desktop_charts import (
    confusion, distribution, learning_curves, model_comparison, probabilities, signals,
)
from training.inference import MODEL_IDS, validate_windows


class GUISmokeTests(unittest.TestCase):
    def test_model_and_channel_metadata(self):
        self.assertEqual(len(LABELS), 6)
        self.assertEqual(len(CHANNELS), 9)
        self.assertEqual(set(MODEL_ORDER), set(MODEL_IDS))
        self.assertEqual(set(MODEL_META), set(MODEL_IDS))

    def test_validation_input_contract(self):
        one = validate_windows(np.zeros((128, 9), dtype=np.float64))
        self.assertEqual(one.shape, (1, 128, 9))
        self.assertEqual(one.dtype, np.float32)
        self.assertEqual(validate_windows(np.ones((4, 128, 9))).shape, (4, 128, 9))
        with self.assertRaises(ValueError):
            validate_windows(np.ones((128, 3)))
        with self.assertRaises(ValueError):
            validate_windows(np.ones((0, 128, 9)))
        bad = np.zeros((128, 9))
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_windows(bad)

    def test_charts(self):
        rng = np.random.default_rng(42)
        window = rng.normal(size=(128, 9))
        for group in ("Total acceleration", "Body acceleration", "Body gyroscope"):
            fig = signals(window, group)
            self.assertEqual(len(fig.axes[0].lines), 3)
        p = probabilities(np.array([.01, .02, .03, .04, .8, .1]))
        self.assertTrue(p.axes)
        self.assertEqual(len(distribution(np.array([0, 1, 1, 2, 3, 4, 5])).axes[0].patches), 6)
        self.assertTrue(confusion(np.eye(6, dtype=int)).axes)
        self.assertTrue(model_comparison({"lstm": {
            "accuracy": .97, "f1_macro": .97
        }}).axes)

    def test_dont_show_test_metrics_in_validation(self):
        for _, metric in validation_metrics().items():
            self.assertEqual(metric["split"], "val")


if __name__ == "__main__":
    unittest.main()
