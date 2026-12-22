"""Guardrails for one-time final evaluation; tests never run on real test data."""
import csv
import json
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


    def test_repair_chart_from_saved_without_inference(self):
        """Recover only the chart; original metrics and CSV are read-only."""
        with TemporaryDirectory() as temp:
            out = Path(temp) / "final_test"
            out.mkdir()
            rows = []
            fingerprints = {}
            for n, model_id in enumerate(mod.MODEL_IDS):
                digest = f"sha256-test-{n}"
                fingerprints[model_id] = digest
                scores = {
                    "accuracy": .91 + .01 * n,
                    "precision_macro": .90 + .01 * n,
                    "recall_macro": .89 + .01 * n,
                    "f1_macro": .90 + .01 * n,
                }
                (out / f"metrics_{model_id}.json").write_text(json.dumps({
                    "model_id": model_id, "split": "test",
                    "n_samples": mod.TEST_SIZE,
                    "checkpoint_sha256": digest, **scores
                }), encoding="utf-8")
                rows.append({
                    "Model": mod.NAMES[model_id],
                    "Model ID": model_id, "Split": "test",
                    "Samples": mod.TEST_SIZE, "Accuracy": scores["accuracy"],
                    "Precision Macro": scores["precision_macro"],
                    "Recall Macro": scores["recall_macro"],
                    "F1 Macro": scores["f1_macro"], "Checkpoint SHA256": digest,
                })
            with (out / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            (out / "manifest.json").write_text(json.dumps({
                "split": "test", "n_samples": mod.TEST_SIZE,
                "checkpoint_files_sha256": fingerprints
            }), encoding="utf-8")
            csv_before = (out / "comparison.csv").read_bytes()
            with patch.object(mod, "OUT_DIR", out), patch.object(
                mod, "predict", side_effect=AssertionError("No inference allowed")
            ), patch.object(mod, "load_split", side_effect=AssertionError("No data read allowed")):
                mod.repair_chart_from_saved()
                self.assertGreater((out / "comparison.png").stat().st_size, 1000)
                self.assertEqual(csv_before, (out / "comparison.csv").read_bytes())
                with self.assertRaises(FileExistsError):
                    mod.repair_chart_from_saved()


    def test_comparison_plot(self):
        with TemporaryDirectory() as temp:
            rows = [{"Model": "CNN", "Accuracy": .95, "F1 Macro": .94},
                    {"Model": "LSTM", "Accuracy": .96, "F1 Macro": .95}]
            outfile = Path(temp) / "summary.png"
            mod.save_chart(rows, outfile)
            self.assertGreater(outfile.stat().st_size, 1000)
