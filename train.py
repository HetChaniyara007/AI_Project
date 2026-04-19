"""
============================================================
STEP 4 — TRAINING
============================================================
Trains LSTM and Transformer independently, then trains the
ensemble meta-learner on their frozen predictions.
Includes early stopping, checkpointing, and final evaluation.
============================================================
"""

import os
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import Optional

from data_pipeline import build_dataset
from feature_engineering import prepare_data
from models import LSTMModel, TemporalTransformer, EnsembleMLP


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CONFIG = {
    "ticker":       "AAPL",
    "seq_length":   60,
    "batch_size":   64,
    "lr":           1e-3,
    "epochs":       100,
    "patience":     10,      # early stopping patience
    "checkpoint_dir": "checkpoints",
}


# ============================================================
# 4.1  EARLY STOPPING
# ============================================================

class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.best_model_state = None
        self.should_stop = False

    def step(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_model_state = copy.deepcopy(model.state_dict())
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


# ============================================================
# 4.2  TRAINING LOOP (generic for any model)
# ============================================================

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    model_name: str,
    epochs: int = 100,
    lr: float = 1e-3,
    patience: int = 10,
    checkpoint_dir: str = "checkpoints",
) -> nn.Module:
    """
    Train a model with Adam, MSE loss, early stopping, and checkpointing.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    early_stop = EarlyStopping(patience=patience)

    print(f"\n{'='*60}")
    print(f"  Training {model_name}  |  Device: {DEVICE}")
    print(f"{'='*60}")

    for epoch in range(1, epochs + 1):
        # --- Training phase ---
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        # --- Validation phase ---
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                preds = model(X_batch)
                loss = criterion(preds, y_batch)
                val_losses.append(loss.item())

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs}  |  Train Loss: {train_loss:.6f}  |  Val Loss: {val_loss:.6f}")

        # Early stopping check
        if early_stop.step(val_loss, model):
            print(f"  ! Early stopping at epoch {epoch}  (best val loss: {early_stop.best_loss:.6f})")
            break

    # Restore best model weights
    if early_stop.best_model_state is not None:
        model.load_state_dict(early_stop.best_model_state)

    # Save checkpoint
    ckpt_path = os.path.join(checkpoint_dir, f"{model_name}_best.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"  OK Saved best checkpoint -> {ckpt_path}")

    return model


# ============================================================
# 4.3  TRAIN ENSEMBLE META-LEARNER
# ============================================================

def train_ensemble(
    lstm_model: nn.Module,
    transformer_model: nn.Module,
    val_loader: DataLoader,
    epochs: int = 50,
    lr: float = 1e-3,
    checkpoint_dir: str = "checkpoints",
) -> EnsembleMLP:
    """
    Train the EnsembleMLP using frozen LSTM & Transformer predictions
    on the validation set.
    """
    print(f"\n{'='*60}")
    print(f"  Training Ensemble Meta-Learner")
    print(f"{'='*60}")

    # Generate predictions from frozen base models
    lstm_model.eval()
    transformer_model.eval()

    all_pred_a, all_pred_b, all_targets = [], [], []
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(DEVICE)
            pred_a = lstm_model(X_batch).cpu()
            pred_b = transformer_model(X_batch).cpu()
            all_pred_a.append(pred_a)
            all_pred_b.append(pred_b)
            all_targets.append(y_batch)

    pred_a_tensor = torch.cat(all_pred_a)
    pred_b_tensor = torch.cat(all_pred_b)
    targets_tensor = torch.cat(all_targets)

    # Create ensemble dataset
    ens_dataset = TensorDataset(pred_a_tensor, pred_b_tensor, targets_tensor)
    ens_loader = DataLoader(ens_dataset, batch_size=64, shuffle=True)

    # Train ensemble
    ensemble = EnsembleMLP().to(DEVICE)
    optimizer = torch.optim.Adam(ensemble.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for epoch in range(1, epochs + 1):
        ensemble.train()
        losses = []
        for pa, pb, y in ens_loader:
            pa, pb, y = pa.to(DEVICE), pb.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            pred = ensemble(pa, pb)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs}  |  Loss: {np.mean(losses):.6f}")

    # Save
    os.makedirs(checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(checkpoint_dir, "ensemble_best.pt")
    torch.save(ensemble.state_dict(), ckpt_path)
    print(f"  OK Saved ensemble checkpoint -> {ckpt_path}")

    return ensemble


# ============================================================
# 4.4  EVALUATION METRICS
# ============================================================

def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    target_scaler,
    model_name: str,
    is_ensemble: bool = False,
    lstm_model: Optional[nn.Module] = None,
    transformer_model: Optional[nn.Module] = None,
) -> dict:
    """
    Compute RMSE and MAE on the test set (in original price scale).
    """
    model.eval()
    if lstm_model:
        lstm_model.eval()
    if transformer_model:
        transformer_model.eval()

    all_preds, all_targets = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(DEVICE)
            if is_ensemble and lstm_model and transformer_model:
                pred_a = lstm_model(X_batch)
                pred_b = transformer_model(X_batch)
                preds = model(pred_a, pred_b).cpu()
            else:
                preds = model(X_batch).cpu()
            all_preds.append(preds)
            all_targets.append(y_batch)

    preds_np = torch.cat(all_preds).numpy().reshape(-1, 1)
    targets_np = torch.cat(all_targets).numpy().reshape(-1, 1)

    # Inverse transform to original scale
    preds_orig = target_scaler.inverse_transform(preds_np).flatten()
    targets_orig = target_scaler.inverse_transform(targets_np).flatten()

    rmse = float(np.sqrt(np.mean((preds_orig - targets_orig) ** 2)))
    mae = float(np.mean(np.abs(preds_orig - targets_orig)))

    print(f"\n  {model_name} — Test RMSE: {rmse:.2f}  |  Test MAE: {mae:.2f}")
    return {"model": model_name, "RMSE": rmse, "MAE": mae}


# ============================================================
# 4.5  MAIN TRAINING PIPELINE
# ============================================================

def run_training_pipeline(
    ticker: str = "AAPL",
    newsapi_key: Optional[str] = None,
) -> dict:
    """
    Full training pipeline:
      1. Build dataset
      2. Feature engineering
      3. Train LSTM
      4. Train Transformer
      5. Train Ensemble
      6. Evaluate all three
    """
    # --- Data ---
    print("\n" + "=" * 60)
    print("  PHASE 1: DATA PIPELINE")
    print("=" * 60)
    df = build_dataset(ticker=ticker, newsapi_key=newsapi_key)

    # --- Feature engineering ---
    print("\n" + "=" * 60)
    print("  PHASE 2: FEATURE ENGINEERING")
    print("=" * 60)
    data = prepare_data(df, seq_length=CONFIG["seq_length"])

    # Create DataLoaders
    train_ds = TensorDataset(data["X_train"], data["y_train"])
    val_ds   = TensorDataset(data["X_val"],   data["y_val"])
    test_ds  = TensorDataset(data["X_test"],  data["y_test"])

    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=False)
    val_loader   = DataLoader(val_ds,   batch_size=CONFIG["batch_size"], shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=CONFIG["batch_size"], shuffle=False)

    n_features = data["X_train"].shape[2]

    # --- Train LSTM ---
    print("\n" + "=" * 60)
    print("  PHASE 3: TRAINING MODELS")
    print("=" * 60)
    lstm_model = LSTMModel(input_size=n_features)
    lstm_model = train_model(
        lstm_model, train_loader, val_loader,
        model_name="LSTM",
        epochs=CONFIG["epochs"],
        lr=CONFIG["lr"],
        patience=CONFIG["patience"],
        checkpoint_dir=CONFIG["checkpoint_dir"],
    )

    # --- Train Transformer ---
    transformer_model = TemporalTransformer(input_size=n_features)
    transformer_model = train_model(
        transformer_model, train_loader, val_loader,
        model_name="Transformer",
        epochs=CONFIG["epochs"],
        lr=CONFIG["lr"],
        patience=CONFIG["patience"],
        checkpoint_dir=CONFIG["checkpoint_dir"],
    )

    # --- Train Ensemble ---
    ensemble_model = train_ensemble(
        lstm_model, transformer_model, val_loader,
        epochs=50,
        lr=CONFIG["lr"],
        checkpoint_dir=CONFIG["checkpoint_dir"],
    )

    # --- Evaluate ---
    print("\n" + "=" * 60)
    print("  PHASE 4: EVALUATION")
    print("=" * 60)
    target_scaler = data["target_scaler"]

    res_lstm = evaluate_model(lstm_model, test_loader, target_scaler, "LSTM")
    res_tfm  = evaluate_model(transformer_model, test_loader, target_scaler, "Transformer")
    res_ens  = evaluate_model(
        ensemble_model, test_loader, target_scaler, "Ensemble",
        is_ensemble=True, lstm_model=lstm_model, transformer_model=transformer_model,
    )

    print("\n" + "=" * 60)
    print("  FINAL RESULTS")
    print("=" * 60)
    for r in [res_lstm, res_tfm, res_ens]:
        print(f"  {r['model']:15s}  RMSE: {r['RMSE']:10.2f}  |  MAE: {r['MAE']:10.2f}")

    return {
        "lstm_model": lstm_model,
        "transformer_model": transformer_model,
        "ensemble_model": ensemble_model,
        "data": data,
        "results": [res_lstm, res_tfm, res_ens],
    }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    results = run_training_pipeline(ticker="AAPL")
