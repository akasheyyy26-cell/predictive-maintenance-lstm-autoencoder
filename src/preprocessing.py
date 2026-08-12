"""
Preprocessing pipeline: raw 1D signal -> normalized, windowed sequences
ready for an LSTM.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler


def create_sliding_windows(signal: np.ndarray, window_size: int, stride: int = 1) -> np.ndarray:
    """
    Converts a 1D signal into overlapping fixed-length windows.

    e.g. signal = [1,2,3,4,5,6], window_size=3, stride=1
      -> [[1,2,3], [2,3,4], [3,4,5], [4,5,6]]

    Returns shape (num_windows, window_size, 1) — the trailing 1 is the
    "num_features" dimension LSTM expects (we only have 1 sensor channel here;
    add more columns to the input signal for multi-sensor fusion).
    """
    windows = []
    for start in range(0, len(signal) - window_size + 1, stride):
        windows.append(signal[start:start + window_size])
    windows = np.array(windows, dtype=np.float32)
    return windows[..., np.newaxis]  # (num_windows, window_size, 1)


def window_labels(labels: np.ndarray, window_size: int, stride: int = 1) -> np.ndarray:
    """
    A window is labeled anomalous if ANY point inside it is anomalous —
    matches how you'd want an early-warning system to behave (flag the
    window the moment trouble starts appearing, not only once it dominates).
    """
    out = []
    for start in range(0, len(labels) - window_size + 1, stride):
        out.append(int(labels[start:start + window_size].max()))
    return np.array(out, dtype=np.int64)


def prepare_datasets(df, window_size: int = 50, stride: int = 5, train_frac: float = 0.6, val_frac: float = 0.2):
    """
    Splits the signal in TIME ORDER (no shuffling) into train/val/test,
    fits the scaler ONLY on the normal-labeled training portion, then builds
    sliding windows for each split.

    Returns a dict with train/val/test windows + labels, and the fitted scaler.
    """
    signal = df["signal"].values.astype(np.float32)
    labels = df["label"].values.astype(np.int64)

    n = len(signal)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_signal, train_labels = signal[:train_end], labels[:train_end]
    val_signal, val_labels = signal[train_end:val_end], labels[train_end:val_end]
    test_signal, test_labels = signal[val_end:], labels[val_end:]

    # Fit scaler ONLY on normal training data (label == 0) — this is
    # important: we want "normal" to be well-defined by data the model
    # will actually be trained to reconstruct.
    normal_train_signal = train_signal[train_labels == 0]
    scaler = StandardScaler()
    scaler.fit(normal_train_signal.reshape(-1, 1))

    def scale(x):
        return scaler.transform(x.reshape(-1, 1)).flatten()

    train_signal_s = scale(train_signal)
    val_signal_s = scale(val_signal)
    test_signal_s = scale(test_signal)

    data = {}
    for split_name, sig, lab in [
        ("train", train_signal_s, train_labels),
        ("val", val_signal_s, val_labels),
        ("test", test_signal_s, test_labels),
    ]:
        X = create_sliding_windows(sig, window_size, stride)
        y = window_labels(lab, window_size, stride)
        data[f"X_{split_name}"] = X
        data[f"y_{split_name}"] = y

    # For training the autoencoder, keep ONLY normal windows —
    # this is the core trick that makes unsupervised anomaly detection work.
    normal_mask = data["y_train"] == 0
    data["X_train_normal_only"] = data["X_train"][normal_mask]

    data["scaler"] = scaler
    return data
