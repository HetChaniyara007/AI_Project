"""
============================================================
STEP 2 — FEATURE ENGINEERING
============================================================
Takes the merged DataFrame from data_pipeline.py, scales
features, creates rolling sequences, and produces PyTorch
tensors for training / validation / testing.
============================================================
"""

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, Optional


# ============================================================
# 2.1  SCALE FEATURES  (fit on train only)
# ============================================================

def scale_features(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray, MinMaxScaler, MinMaxScaler, list[str]]:
    """
    Apply MinMaxScaler to all feature columns.
    The scaler is fit ONLY on the training portion to prevent data leakage.

    Parameters
    ----------
    df         : DataFrame with a 'Close' column and other feature columns.
    train_ratio: fraction of data used for training (scaler fitting).

    Returns
    -------
    features_scaled : np.ndarray  — all columns scaled
    target_scaled   : np.ndarray  — 'Close' column scaled separately
    feature_scaler  : fitted MinMaxScaler for features
    target_scaler   : fitted MinMaxScaler for the target (Close)
    feature_names   : list of feature column names (in order)
    """
    feature_names = [c for c in df.columns]  # all columns are features
    data = df[feature_names].values.astype(np.float32)

    # Separate target (Close price)
    close_idx = feature_names.index("Close")
    target = data[:, close_idx].reshape(-1, 1)

    # Determine train split boundary
    train_end = int(len(data) * train_ratio)

    # --- Feature scaler (fit on training data only) ---
    feature_scaler = MinMaxScaler(feature_range=(0, 1))
    feature_scaler.fit(data[:train_end])
    features_scaled = feature_scaler.transform(data)

    # --- Target scaler (fit on training data only) ---
    target_scaler = MinMaxScaler(feature_range=(0, 1))
    target_scaler.fit(target[:train_end])
    target_scaled = target_scaler.transform(target)

    return features_scaled, target_scaled, feature_scaler, target_scaler, feature_names


# ============================================================
# 2.2  CREATE ROLLING SEQUENCES
# ============================================================

def create_sequences(
    features: np.ndarray,
    target: np.ndarray,
    seq_length: int = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sliding-window sequences.

    Each sample X[i] contains `seq_length` consecutive rows of features.
    Each label  y[i] is the target value at the NEXT time step.

    Parameters
    ----------
    features   : (N, num_features) scaled feature matrix
    target     : (N, 1) scaled target vector
    seq_length : lookback window size

    Returns
    -------
    X : (num_samples, seq_length, num_features)
    y : (num_samples,)
    """
    X, y = [], []
    for i in range(seq_length, len(features)):
        X.append(features[i - seq_length : i])
        y.append(target[i, 0])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ============================================================
# 2.3  TRAIN / VAL / TEST SPLIT  (chronological)
# ============================================================

def split_data(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor]:
    """
    Split sequenced data into train / val / test in chronological order.
    Never shuffles — preserves time ordering.

    Splits: 80% train, 10% val, 10% test.

    Returns
    -------
    X_train, y_train, X_val, y_val, X_test, y_test  — all torch.FloatTensors
    """
    n = len(X)
    train_end = int(n * train_ratio)
    val_end   = int(n * (train_ratio + val_ratio))

    X_train = torch.FloatTensor(X[:train_end])
    y_train = torch.FloatTensor(y[:train_end])

    X_val   = torch.FloatTensor(X[train_end:val_end])
    y_val   = torch.FloatTensor(y[train_end:val_end])

    X_test  = torch.FloatTensor(X[val_end:])
    y_test  = torch.FloatTensor(y[val_end:])

    print(f"[FEATURES] Train: {X_train.shape[0]}  |  Val: {X_val.shape[0]}  |  Test: {X_test.shape[0]}")
    print(f"[FEATURES] Sequence shape: {X_train.shape}  (samples, seq_len, features)")

    return X_train, y_train, X_val, y_val, X_test, y_test


# ============================================================
# 2.4  CONVENIENCE: full pipeline
# ============================================================

def prepare_data(
    df: pd.DataFrame,
    seq_length: int = 60,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> dict:
    """
    Full feature-engineering pipeline:
      DataFrame → scale → sequence → split → tensors.

    Returns
    -------
    dict with keys:
        X_train, y_train, X_val, y_val, X_test, y_test,
        feature_scaler, target_scaler, feature_names
    """
    print("[FEATURES] Scaling features ...")
    features_scaled, target_scaled, feat_scaler, tgt_scaler, feat_names = \
        scale_features(df, train_ratio=train_ratio)

    print(f"[FEATURES] Creating sequences (window={seq_length}) ...")
    X, y = create_sequences(features_scaled, target_scaled, seq_length=seq_length)

    X_train, y_train, X_val, y_val, X_test, y_test = \
        split_data(X, y, train_ratio=train_ratio, val_ratio=val_ratio)

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val":   X_val,   "y_val":   y_val,
        "X_test":  X_test,  "y_test":  y_test,
        "feature_scaler": feat_scaler,
        "target_scaler":  tgt_scaler,
        "feature_names":  feat_names,
    }


# ============================================================
# MAIN — standalone test
# ============================================================

if __name__ == "__main__":
    from data_pipeline import build_dataset

    df = build_dataset(ticker="RELIANCE.NS", save_csv=False)
    result = prepare_data(df)

    print(f"\n--- Shapes ---")
    for k in ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]:
        print(f"  {k}: {result[k].shape}")
    print(f"  Features: {result['feature_names']}")
