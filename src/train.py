import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from data.generate_synthetic_data import generate_synthetic_vibration_data
from src.preprocessing import prepare_datasets
from src.model import LSTMAutoencoder

WINDOW_SIZE = 50
STRIDE = 5
BATCH_SIZE = 32
NUM_EPOCHS = 30
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    print(f"Using device: {DEVICE}")

    # Swap this line for a real dataset loader (CWRU/CMAPSS) when ready.
    df = generate_synthetic_vibration_data()

    data = prepare_datasets(df, window_size=WINDOW_SIZE, stride=STRIDE)

    X_train = torch.tensor(data["X_train_normal_only"])
    X_val_all = torch.tensor(data["X_val"])
    y_val = data["y_val"]
    # Validate reconstruction quality on normal-only val windows (standard practice —
    # we care about how well it reconstructs normal, not anomalies, during training)
    X_val_normal = X_val_all[y_val == 0]

    train_loader = DataLoader(TensorDataset(X_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_normal), batch_size=BATCH_SIZE, shuffle=False)

    model = LSTMAutoencoder(input_dim=1, hidden_dim=32, latent_dim=16).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    train_losses, val_losses = [], []

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        epoch_train_loss = 0.0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(DEVICE)
            optimizer.zero_grad()
            reconstruction = model(batch_x)
            loss = criterion(reconstruction, batch_x)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item() * batch_x.size(0)
        epoch_train_loss /= len(train_loader.dataset)

        model.eval()
        epoch_val_loss = 0.0
        with torch.no_grad():
            for (batch_x,) in val_loader:
                batch_x = batch_x.to(DEVICE)
                reconstruction = model(batch_x)
                loss = criterion(reconstruction, batch_x)
                epoch_val_loss += loss.item() * batch_x.size(0)
        epoch_val_loss /= len(val_loader.dataset)

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{NUM_EPOCHS} | train loss {epoch_train_loss:.5f} | val loss {epoch_val_loss:.5f}")

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), "best_model.pt")

    print(f"\nBest val loss: {best_val_loss:.5f}. Saved to best_model.pt")
    np.save("train_losses.npy", np.array(train_losses))
    np.save("val_losses.npy", np.array(val_losses))

    # Save prepared test data for the evaluation script
    np.save("X_test.npy", data["X_test"])
    np.save("y_test.npy", data["y_test"])
    np.save("X_train_normal_only.npy", data["X_train_normal_only"])


if __name__ == "__main__":
    main()
