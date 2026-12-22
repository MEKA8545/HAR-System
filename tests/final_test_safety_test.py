"""Guardrails for one-time final evaluation; tests never run on real test data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from evaluation import final_test as mod


class FinalEvaluationSafetyTests(TestCase):
    def test_check_requires_four_checkpoints_and_valid_arrays(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "data" / "processed").mkdir(parents=True)
            (root / "saved_models").mkdir()
            x = np.zeros((2947, 128, 9), dtype="float32")
            y = np.zeros((2947,), dtype="int64")
            np.save(root / "data" / "processed" / "X_test.npy", x)
            np.save(root / "data" / "processed" / "y_test.npy", y)
            for key in mod.MODEL_IDS:
                (root / "saved_models" / f"{key}.keras").write_bytes(b"test stub")
            available = {key: root / "saved_models" / f"{key}.keras" for key in mod.MODEL_IDS}
            with patch.object(mod, "ROOT", root), patch.object(mod, "OUT_DIR", root / "results" / "final_test"), patch.object(mod, "available_models", return_value=available):
                self.assertEqual(set(mod.check_readiness()), set(mod.MODEL_IDS))
                (root / "results" / "final_test").mkdir(parents=True)
                (root / "results" / "final_test" / "comparison.csv").write_text("already evaluated")
                with self.assertRaises(FileExistsError):
                    mod.check_readiness()

    def test_check_rejects_missing_model(self):
        with patch.object(mod, "available_models", return_value={"cnn": Path("cnn.keras")}):
            with self.assertRaises(FileNotFoundError):
                mod.check_readiness()

    def test_comparison_plot(self):
        with TemporaryDirectory() as temp:
            rows = [{"Model": "CNN", "Accuracy": .95, "Macro F1": .94},
                    {"Model": "LSTM", "Accuracy": .96, "Macro F1": .95}]
            outfile = Path(temp) / "summary.png"
            mod.save_chart(rows, outfile)
            self.assertGreater(outfile.stat().st_size, 1000)
