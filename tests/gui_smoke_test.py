"""GUI and inference-contract smoke tests (no trained model or test data needed).

From repo root:
    python -m unittest tests.gui_smoke_test -v
"""
import unittest

import matplotlib.pyplot as plt
import numpy as np

from gui.visuals import (
    CHANNELS, LABELS, MODEL_META, class_f1_table, comparison_figure,
    confusion_figure, distribution_figure, history_figure, sensor_figure,
    validation_metrics,
)
from training.inference import MODEL_IDS, validate_windows


class GuiSmokeTest(unittest.TestCase):
    def test_common_metadata(self):
        self.assertEqual(len(CHANNELS), 9)
        self.assertEqual(len(LABELS), 6)
        self.assertEqual(set(MODEL_IDS), set(MODEL_META))

    def test_window_shape_and_dtype(self):
        one = np.zeros((128, 9), dtype=np.float64)
        prepared = validate_windows(one)
        self.assertEqual(prepared.shape, (1, 128, 9))
        self.assertEqual(prepared.dtype, np.float32)
        self.assertEqual(validate_windows(np.zeros((3, 128, 9))).shape, (3, 128, 9))

    def test_invalid_window_rejected(self):
        for value in (np.zeros((128, 6)), np.zeros((0, 128, 9)), np.ones((128, 9), dtype=object)):
            with self.subTest(shape=value.shape):
                with self.assertRaises(ValueError):
                    validate_windows(value)
        broken = np.zeros((128, 9))
        broken[10, 1] = np.nan
        with self.assertRaises(ValueError):
            validate_windows(broken)

    def test_sensor_charts(self):
        sample = np.random.default_rng(42).normal(size=(128, 9))
        for group in ("Body acceleration", "Body gyroscope", "Total acceleration"):
            with self.subTest(group=group):
                fig = sensor_figure(sample, group)
                self.assertEqual(len(fig.axes[0].lines), 3)
                plt.close(fig)

    def test_validation_plot_and_metrics(self):
        sample_metric = {
            "split": "val", "n_samples": 12, "accuracy": .75, "f1_macro": .72,
            "precision_macro": .78, "recall_macro": .73,
            "confusion_matrix": np.eye(6, dtype=int).tolist(),
            "per_class": {
                name: {"precision": .8, "recall": .8, "f1-score": .8, "support": 2}
                for name in LABELS
            },
        }
        charts = [
            comparison_figure({"lstm": sample_metric}),
            distribution_figure(np.array([0, 1, 1, 2, 3, 4, 5])),
            confusion_figure(sample_metric),
        ]
        for chart in charts:
            self.assertTrue(chart.axes)
            plt.close(chart)
        table = class_f1_table(sample_metric)
        self.assertEqual(len(table), 6)
        self.assertEqual(table.iloc[0]["F1"], .8)

    def test_optional_metrics_only_use_validation(self):
        for model_id, metric in validation_metrics().items():
            self.assertIn(model_id, MODEL_IDS)
            self.assertEqual(metric["split"], "val")


if __name__ == "__main__":
    unittest.main()
