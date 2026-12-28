# Shared data contract v1

## Input
One sample: float32 array (128, 9). Batch: (N, 128, 9). Sampling rate 50 Hz, window duration 2.56 s, original windows overlap 50%. Preserve time order. UCI already supplies windows. Use inertial signals, not 561 engineered features.

Fixed channel order (file names in Inertial Signals):
1. total_acc_x
2. total_acc_y
3. total_acc_z
4. body_acc_x
5. body_acc_y
6. body_acc_z
7. body_gyro_x
8. body_gyro_y
9. body_gyro_z

## Labels
Use integer labels int64, shape (N,), original UCI labels minus one. 0 Walking; 1 Walking Upstairs; 2 Walking Downstairs; 3 Sitting; 4 Standing; 5 Laying. Model output is six probabilities in this order (softmax).

## Split and normalization
Keep official 9 test subjects untouched. From official 21 training subjects choose 4 validation and 17 training subjects (seed 42 proposed; record exact IDs, verify class coverage and no overlap). Do not split randomly by window. Fit per-channel mean/std over training windows and time axes only; replace zero std with 1, apply same parameters to validation and test. Record actual method; if changed, coordinate all members and version the contract. No fitting on test/validation. Check finite values and aligned rows across all channels, subjects and labels. Do not blindly delete overlapping windows.

## Required outputs under data/processed/ (local, not git)
- X_train.npy, X_val.npy, X_test.npy (float32)
- y_train.npy, y_val.npy, y_test.npy (int64)
- subject_train.npy, subject_val.npy, subject_test.npy (int64)
- normalization.npz (mean and std, each shape (9,))
- label_mapping.json (string keys 0..5, names from config/project.json)
- preprocessing_config.json (channel order, method, seed, subject IDs, counts, dataset version/checksums)

GUI inference on new compatible windows must apply the identical preprocessing once; processed test samples must not be normalized twice. Arbitrary phone sensor data is not guaranteed compatible. See the [root README](../README.md) for setup, source downloads and demo instructions.
