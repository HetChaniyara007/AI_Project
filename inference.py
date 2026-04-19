"""
============================================================
STEP 5 — UNCERTAINTY ESTIMATION (MC Dropout Inference)
============================================================
Run the LSTM model N times with dropout active to produce:
  - Mean prediction (point estimate)
  - Standard deviation (uncertainty)
  - 95% confidence interval
  - Confidence score
============================================================
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional

from models import LSTMModel, TemporalTransformer, EnsembleMLP


# ============================================================
# 5.1  MC DROPOUT FORWARD PASSES
# ============================================================

def mc_dropout_predict(
    model: LSTMModel,
    x: torch.Tensor,
    n_samples: int = 100,
    device: Optional[torch.device] = None,
) -> dict:
    """
    Run N stochastic forward passes through the LSTM with dropout active.

    Parameters
    ----------
    model     : trained LSTMModel
    x         : input tensor, shape (1, seq_len, n_features) or (seq_len, n_features)
    n_samples : number of MC forward passes (default 100)
    device    : torch device

    Returns
    -------
    dict with keys:
        predicted_price  : float — mean prediction
        lower_bound      : float — 95% CI lower
        upper_bound      : float — 95% CI upper
        std              : float — standard deviation
        confidence       : float — 1 − normalised_std  (0–1 scale)
        all_predictions  : np.ndarray of shape (n_samples,)
    """
    if device is None:
        device = next(model.parameters()).device

    # Ensure batch dimension
    if x.dim() == 2:
        x = x.unsqueeze(0)  # (1, seq_len, features)
    x = x.to(device)

    # CRITICAL: set model to train mode so dropout stays active,
    # but use torch.no_grad() to avoid gradient computation.
    model.train()

    predictions = []
    with torch.no_grad():
        for _ in range(n_samples):
            pred = model(x).cpu().numpy()
            predictions.append(pred.flatten()[0])

    predictions = np.array(predictions)

    # Statistics
    mean_pred = float(np.mean(predictions))
    std_pred = float(np.std(predictions))

    # 95% confidence interval: mean ± 1.96 × std
    lower = mean_pred - 1.96 * std_pred
    upper = mean_pred + 1.96 * std_pred

    # Confidence score: 1 − normalised_std
    # Normalise std relative to the mean (coefficient of variation)
    if abs(mean_pred) > 1e-8:
        normalised_std = std_pred / abs(mean_pred)
    else:
        normalised_std = std_pred

    confidence = float(np.clip(1.0 - normalised_std, 0.0, 1.0))

    return {
        "predicted_price": mean_pred,
        "lower_bound":     lower,
        "upper_bound":     upper,
        "std":             std_pred,
        "confidence":      confidence,
        "all_predictions": predictions,
    }


# ============================================================
# 5.2  MULTI-STEP FORECAST (next N days)
# ============================================================

def forecast_n_days(
    lstm_model: LSTMModel,
    transformer_model: TemporalTransformer,
    ensemble_model: EnsembleMLP,
    last_sequence: torch.Tensor,
    target_scaler,
    n_days: int = 7,
    mc_samples: int = 100,
    device: Optional[torch.device] = None,
) -> dict:
    """
    Produce an N-day ahead forecast with confidence intervals.

    Uses a recursive strategy: each predicted day is appended to the
    sequence for the next prediction. The Close price column is updated
    with the ensemble prediction.

    Parameters
    ----------
    lstm_model, transformer_model, ensemble_model : trained models
    last_sequence  : (seq_len, n_features) — the most recent 60-day window
    target_scaler  : fitted MinMaxScaler for inverse-transforming prices
    n_days         : number of days to forecast
    mc_samples     : MC Dropout samples per step
    device         : torch device

    Returns
    -------
    dict with keys:
        predictions : list of floats (original scale prices)
        lower_bounds: list of floats
        upper_bounds: list of floats
        confidences : list of floats
    """
    if device is None:
        device = next(lstm_model.parameters()).device

    current_seq = last_sequence.clone().to(device)  # (seq_len, features)

    preds, lowers, uppers, confs = [], [], [], []

    for day in range(n_days):
        x = current_seq.unsqueeze(0)  # (1, seq_len, features)

        # --- MC Dropout uncertainty from LSTM ---
        mc_result = mc_dropout_predict(lstm_model, x, n_samples=mc_samples, device=device)

        # --- Point predictions from both models ---
        transformer_model.eval()
        ensemble_model.eval()
        with torch.no_grad():
            pred_lstm = torch.tensor([mc_result["predicted_price"]], device=device)
            pred_tfm = transformer_model(x).flatten()

            # Ensemble prediction
            pred_ens = ensemble_model(pred_lstm, pred_tfm).cpu().numpy().flatten()[0]

        # Inverse-transform to original price scale
        pred_price = target_scaler.inverse_transform([[pred_ens]])[0, 0]
        lower_price = target_scaler.inverse_transform([[mc_result["lower_bound"]]])[0, 0]
        upper_price = target_scaler.inverse_transform([[mc_result["upper_bound"]]])[0, 0]

        preds.append(float(pred_price))
        lowers.append(float(lower_price))
        uppers.append(float(upper_price))
        confs.append(float(mc_result["confidence"]))

        # --- Update sequence for next step (recursive) ---
        # Shift window forward: drop first row, append new prediction row
        new_row = current_seq[-1].clone()  # copy last row's features
        # Update the Close price column (index 3 in standard OHLCV order)
        # We use the scaled ensemble prediction for the next step
        new_row[3] = float(pred_ens)  # Close is typically column index 3
        current_seq = torch.cat([current_seq[1:], new_row.unsqueeze(0)], dim=0)

    return {
        "predictions":  preds,
        "lower_bounds": lowers,
        "upper_bounds": uppers,
        "confidences":  confs,
    }


# ============================================================
# 5.3  SINGLE-STEP INFERENCE  (convenience)
# ============================================================

def predict_single(
    lstm_model: LSTMModel,
    transformer_model: TemporalTransformer,
    ensemble_model: EnsembleMLP,
    x: torch.Tensor,
    target_scaler,
    mc_samples: int = 100,
    device: Optional[torch.device] = None,
) -> dict:
    """
    Single-step prediction with uncertainty and all model outputs.

    Returns
    -------
    dict with keys:
        lstm_pred, transformer_pred, ensemble_pred  (original scale)
        lower_bound, upper_bound, confidence
    """
    if device is None:
        device = next(lstm_model.parameters()).device

    if x.dim() == 2:
        x = x.unsqueeze(0)
    x = x.to(device)

    # MC Dropout on LSTM
    mc = mc_dropout_predict(lstm_model, x, n_samples=mc_samples, device=device)

    # Transformer prediction
    transformer_model.eval()
    with torch.no_grad():
        pred_tfm_scaled = transformer_model(x).cpu().numpy().flatten()[0]

    # Ensemble prediction
    ensemble_model.eval()
    with torch.no_grad():
        pred_lstm_t = torch.tensor([mc["predicted_price"]], device=device)
        pred_tfm_t = torch.tensor([pred_tfm_scaled], device=device)
        pred_ens_scaled = ensemble_model(pred_lstm_t, pred_tfm_t).cpu().numpy().flatten()[0]

    # Inverse transform
    lstm_price = target_scaler.inverse_transform([[mc["predicted_price"]]])[0, 0]
    tfm_price = target_scaler.inverse_transform([[pred_tfm_scaled]])[0, 0]
    ens_price = target_scaler.inverse_transform([[pred_ens_scaled]])[0, 0]
    lower = target_scaler.inverse_transform([[mc["lower_bound"]]])[0, 0]
    upper = target_scaler.inverse_transform([[mc["upper_bound"]]])[0, 0]

    return {
        "lstm_pred":        float(lstm_price),
        "transformer_pred": float(tfm_price),
        "ensemble_pred":    float(ens_price),
        "lower_bound":      float(lower),
        "upper_bound":      float(upper),
        "confidence":       float(mc["confidence"]),
    }


# ============================================================
# MAIN — standalone test
# ============================================================

if __name__ == "__main__":
    print("Inference module loaded. Use predict_single() or forecast_n_days().")
    print("Run train.py first to generate model checkpoints.")
