"""Amr's CNN model contract and checkpoint smoke tests (synthetic only).

Does not read, modify, or evaluate any official HAR train/val/test files.
Run: python -m unittest tests.cnn_contract_test -v
"""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tensorflow as tf

from models.cnn.model import build_model
from models.cnn.train import BestMacroF1Checkpoint, compile_model


class CNNContractTest(unittest.TestCase):
    def test_architecture_output_and_size(self):
        model = build_model()
        self.assertEqual(tuple(model.input_shape[1:]), (128, 9))
        self.assertEqual(tuple(model.output_shape[1:]), (6,))
        self.assertEqual(model.count_params(), 86854)
        rng = np.random.default_rng(42)
        output = np.asarray(model.predict(rng.normal(size=(3, 128, 9)).astype("float32"), verbose=0))
        self.assertEqual(output.shape, (3, 6))
        self.assertTrue(np.allclose(output.sum(axis=1), 1, atol=1e-4))
        self.assertTrue(np.isfinite(output).all())

    def test_real_checkpoint_callback_saves_and_reloads(self):
        tf.keras.utils.set_random_seed(42)
        rng = np.random.default_rng(42)
        x = rng.normal(size=(32, 128, 9)).astype("float32")
        y = rng.integers(0, 6, size=(32,), dtype=np.int64)
        x_val = rng.normal(size=(12, 128, 9)).astype("float32")
        y_val = np.tile(np.arange(6), 2).astype("int64")
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "cnn.keras"
            model = compile_model(build_model())
            checker = BestMacroF1Checkpoint(x_val, y_val, target)
            model.fit(x, y, batch_size=16, epochs=1,
                      validation_data=(x_val, y_val),
                      callbacks=[checker], verbose=0)
            self.assertTrue(target.is_file())
            restored = tf.keras.models.load_model(target, compile=False)
            p = np.asarray(restored.predict(x_val, verbose=0))
            self.assertEqual(p.shape, (12, 6))


if __name__ == "__main__":
    unittest.main()
