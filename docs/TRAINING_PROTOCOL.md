# Training and evaluation protocol

Run from repo root using python -m <module>. Proposed defaults live in config/project.json; any changes must be logged. Use Python 3.11 and requirements.txt. Each model exposes build_model(input_shape=(128,9), num_classes=6) returning a Keras model with six softmax outputs. Model owner implements architecture and training script; shared helper is provided in training/data.py.

## Fair experiments
Use the same frozen data split and normalization; fixed seed 42, Adam lr 0.001, sparse categorical crossentropy, batch size 64, max 50 epochs, EarlyStopping monitoring val_loss with patience 5 and restore_best_weights=True as starting settings. Record effective settings, device and duration. Baselines should be reasonable and justified. Task 5 changes at least one meaningful architecture or hyperparameter (e.g. standard vs bidirectional LSTM); isolate changes where possible. Select best settings based on validation macro F1 (tie-break lower validation loss), not test. Freeze all four configurations before running final test metrics. If hybrid loses, explain rather than hide it.

## Required handoff (model IDs: cnn, lstm, cnn_lstm, improved)
- models/<id>/model.py, train.py, documentation.md (design justification and run commands)
- saved_models/<id>.keras (share privately; not committed)
- results/<id>/metrics.json: accuracy, precision_macro, recall_macro, f1_macro, confusion_matrix (6x6 counts, true rows/predicted columns), per_class, split (test for final), n_samples. Use evaluation/metrics.py.
- results/<id>/history.csv: epoch, loss, val_loss, accuracy, val_accuracy
- results/<id>/config.json: model/training params, seed, split/version, device, runtime, trainable parameter count, validation selection rationale
- results/<id>/architecture.png (or .md diagram), accuracy.png, loss.png, confusion_matrix.png, error_analysis.md
- Improvement also saves results/improved/tuning.csv (trial/config and validation metrics) and results/comparison.csv (one row per final model).

Use macro precision/recall for consistent multiclass comparison, include per-class metrics. No fabricated metrics. Training curves use training and validation only. The test confusion matrix and scores use the same frozen test set for all models. Save actual artifacts and instructions, not just screenshots. Use a private shared location for large models/arrays; provide checksums and reproducible commands. GUI uses trained models and real outputs only.
