"""
LSTM Autoencoder: compresses a sequence down to a small latent vector
(Encoder), then tries to reconstruct the full original sequence from
just that vector (Decoder).

Trained ONLY on normal data, it gets very good at reconstructing normal
patterns. Fed an abnormal sequence it's never seen, the reconstruction
comes out noticeably wrong — that gap (reconstruction error) is the
anomaly signal.
"""

import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    def __init__(self, input_dim: int = 1, hidden_dim: int = 32, latent_dim: int = 16, num_layers: int = 1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # Encoder: reads the whole window step by step, keeps only the
        # final hidden state as a compressed summary of the sequence.
        self.encoder_lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.encoder_fc = nn.Linear(hidden_dim, latent_dim)

        # Decoder: takes that summary and has to "unfold" it back into a
        # full sequence of the same length.
        self.decoder_fc = nn.Linear(latent_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers, batch_first=True)
        self.output_fc = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, seq_len, input_dim)
        batch_size, seq_len, _ = x.shape

        # --- Encode ---
        _, (h_n, _) = self.encoder_lstm(x)
        latent = self.encoder_fc(h_n[-1])  # (batch, latent_dim) — the compressed summary

        # --- Decode ---
        # Repeat the latent vector across the sequence length so the decoder
        # LSTM has something to read at every timestep.
        decoder_input = self.decoder_fc(latent).unsqueeze(1).repeat(1, seq_len, 1)
        decoded_seq, _ = self.decoder_lstm(decoder_input)
        reconstruction = self.output_fc(decoded_seq)  # (batch, seq_len, input_dim)

        return reconstruction
