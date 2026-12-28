# Course requirements — HAR
Based on the Machine Learning Course Projects handout, Project 1 and common requirements.

## Required
- Explore sensor dataset; preprocess/normalize appropriately; represent as multivariate time-series sequences.
- Split train, validation, test without subject leakage.
- Design your own architecture with input, CNN, LSTM, fully connected and output layers. Justify CNN layers, filter counts, kernels, pooling, LSTM layers/units, standard vs bidirectional LSTM and regularization.
- Four experiments: CNN-only baseline; LSTM-only baseline; proposed CNN-LSTM; at least one meaningful architecture/hyperparameter modification. Compare all and explain whether the hybrid helps; no guaranteed improvement.
- For each model: accuracy, precision, recall, macro F1, confusion matrix, train/validation loss and accuracy curves, short error analysis.
- Proposal: problem, dataset, selected classes, input representation, proposed architecture diagram and rationale.
- Implementation: complete source code/notebook, preprocessing and training pipeline, model implementations and experimental results.
- Every team member should understand their model and explain it; evaluation considers design and technical discussion, not just accuracy.

## Team decisions (not instructor mandates)
Python 3.11, TensorFlow/Keras, 9-channel windows, frozen subject-wise split, shared macro metrics, common defaults. The team implemented an optional native Tkinter desktop GUI during integration (not Streamlit); no hardware or live sensor capture is required. The final report is in [FINAL_EVALUATION.md](FINAL_EVALUATION.md). No deadline or grade assumptions.
