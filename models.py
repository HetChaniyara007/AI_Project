"""
============================================================
STEP 3 — MODELS
============================================================
Model A : LSTM with MC (Monte-Carlo) Dropout
Model B : Temporal Transformer
Ensemble: 2-layer MLP meta-learner combining A & B
============================================================
"""

import math
import torch
import torch.nn as nn


# ============================================================
# 3.1  MODEL A — LSTM WITH MC DROPOUT
# ============================================================

class LSTMModel(nn.Module):
    """
    2-layer LSTM with Monte-Carlo Dropout.

    Key design: Dropout is applied via `nn.Dropout` layers that
    remain active even at inference time when we call `model.train()`.
    This lets us sample stochastic forward passes for uncertainty.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM backbone —
        # NOTE: We set `dropout=0` in the LSTM itself and add our own
        # nn.Dropout so we have explicit control for MC Dropout.
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0,  # handled manually below
        )

        # MC Dropout layers (remain active at inference via model.train())
        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)

        # Output head
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, seq_len, input_size)

        Returns
        -------
        out : (batch,)  — predicted price (single value)
        """
        # LSTM forward
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden)

        # Take the last time step
        last_hidden = lstm_out[:, -1, :]  # (batch, hidden)

        # MC Dropout → fully connected
        out = self.dropout1(last_hidden)
        out = self.fc(out)                 # (batch, 1)
        out = out.squeeze(-1)              # (batch,)
        return out


# ============================================================
# 3.2  MODEL B — TEMPORAL TRANSFORMER
# ============================================================

class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class TemporalTransformer(nn.Module):
    """
    Transformer-based time-series model.

    Input projection → Positional Encoding → TransformerEncoder
    → Global Average Pooling → Linear output.
    """

    def __init__(
        self,
        input_size: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Project raw features to d_model dimensions
        self.input_proj = nn.Linear(input_size, d_model)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        # Output head
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, seq_len, input_size)

        Returns
        -------
        out : (batch,)
        """
        # Project to d_model
        x = self.input_proj(x)             # (batch, seq_len, d_model)
        x = self.pos_encoder(x)

        # Transformer encoding
        x = self.transformer_encoder(x)    # (batch, seq_len, d_model)

        # Global average pooling over the sequence dimension
        x = x.mean(dim=1)                  # (batch, d_model)

        # Output
        out = self.fc(x).squeeze(-1)       # (batch,)
        return out


# ============================================================
# 3.3  ENSEMBLE META-LEARNER
# ============================================================

class EnsembleMLP(nn.Module):
    """
    Simple 2-layer MLP that learns to combine predictions
    from Model A (LSTM) and Model B (Transformer).

    Input  : [pred_A, pred_B]  — shape (batch, 2)
    Output : final predicted price  — shape (batch,)
    """

    def __init__(self, hidden_size: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, pred_a: torch.Tensor, pred_b: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        pred_a : (batch,) — LSTM predictions
        pred_b : (batch,) — Transformer predictions

        Returns
        -------
        out : (batch,)
        """
        combined = torch.stack([pred_a, pred_b], dim=1)  # (batch, 2)
        out = self.net(combined).squeeze(-1)              # (batch,)
        return out


# ============================================================
# MAIN — quick smoke test
# ============================================================

if __name__ == "__main__":
    batch, seq_len, n_features = 32, 60, 17
    dummy = torch.randn(batch, seq_len, n_features)

    # Test LSTM
    lstm = LSTMModel(input_size=n_features)
    lstm_out = lstm(dummy)
    print(f"LSTM output shape: {lstm_out.shape}")  # (32,)

    # Test Transformer
    transformer = TemporalTransformer(input_size=n_features)
    tfm_out = transformer(dummy)
    print(f"Transformer output shape: {tfm_out.shape}")  # (32,)

    # Test Ensemble
    ensemble = EnsembleMLP()
    ens_out = ensemble(lstm_out, tfm_out)
    print(f"Ensemble output shape: {ens_out.shape}")  # (32,)
