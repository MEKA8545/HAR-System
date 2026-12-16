"""Run: python -m tests.smoke_test. No trained model or real data needed."""
import numpy as np
from training.data import dummy_data, validate_batch, NUM_CLASSES
from evaluation.metrics import evaluate

def main():
    x, y = dummy_data(100)
    validate_batch(x, y)
    p = np.eye(NUM_CLASSES)[y]
    result = evaluate(y, p, split="dummy")
    assert result["accuracy"] == 1.0
    assert np.asarray(result["confusion_matrix"]).shape == (6, 6)
    print("PASS: shared input and evaluation contracts (synthetic only)")
    print(x.shape, y.shape)

if __name__ == "__main__":
    main()
