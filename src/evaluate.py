import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

from src.model import LSTMAutoencoder

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def reconstruction_errors(model, X: np.ndarray, batch_size: int = 64) -> np.ndarray:
    """Per-window mean squared reconstruction error."""
    model.eval()
    errors = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.tensor(X[start:start + batch_size]).to(DEVICE)
            recon = model(batch)
            mse = ((recon - batch) ** 2).mean(dim=(1, 2))  # mean over seq_len and features
            errors.append(mse.cpu().numpy())
    return np.concatenate(errors)


def main():
    X_train_normal = np.load("X_train_normal_only.npy")
    X_test = np.load("X_test.npy")
    y_test = np.load("y_test.npy")

    model = LSTMAutoencoder(input_dim=1, hidden_dim=32, latent_dim=16).to(DEVICE)
    model.load_state_dict(torch.load("best_model.pt", map_location=DEVICE))

    # Threshold is set from TRAINING (normal) data only — we never look at
    # test labels to pick it, which keeps this a fair, honest evaluation.
    train_errors = reconstruction_errors(model, X_train_normal)
    threshold = np.percentile(train_errors, 99)  # flag the worst 1% of "normal" as the cutoff
    print(f"Reconstruction error threshold (99th percentile of normal training data): {threshold:.6f}")

    test_errors = reconstruction_errors(model, X_test)
    predictions = (test_errors > threshold).astype(int)

    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    cm = confusion_matrix(y_test, predictions)

    print("\n=== Evaluation on test set ===")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1-score:  {f1:.3f}")
    print(f"Confusion matrix [[TN FP] [FN TP]]:\n{cm}")

    # --- Plot: reconstruction error over time with threshold line ---
    plt.figure(figsize=(10, 5))
    normal_idx = np.where(y_test == 0)[0]
    anom_idx = np.where(y_test == 1)[0]
    plt.scatter(normal_idx, test_errors[normal_idx], s=8, label="normal (true)", alpha=0.6)
    plt.scatter(anom_idx, test_errors[anom_idx], s=8, color="red", label="anomalous (true)", alpha=0.6)
    plt.axhline(threshold, color="black", linestyle="--", label=f"threshold ({threshold:.4f})")
    plt.xlabel("Test window index (time order)")
    plt.ylabel("Reconstruction error (MSE)")
    plt.title("LSTM Autoencoder — Reconstruction Error on Test Set")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reconstruction_error_plot.png", dpi=120)
    print("\nSaved plot to reconstruction_error_plot.png")

    with open("results.md", "w") as f:
        f.write("# Evaluation Results\n\n")
        f.write(f"- Threshold (99th percentile of normal train reconstruction error): {threshold:.6f}\n")
        f.write(f"- Precision: {precision:.3f}\n")
        f.write(f"- Recall: {recall:.3f}\n")
        f.write(f"- F1-score: {f1:.3f}\n")
        f.write(f"- Confusion matrix [[TN FP] [FN TP]]: {cm.tolist()}\n")
    print("Saved results.md")


if __name__ == "__main__":
    main()
