"""
train_model.py
==============
Trains an MLP to predict the rollout depth needed for collision detection.

Input:  16 features per timestep (position, velocity, distances to obstacles/target)
Output: collision_step ∈ [0, 100]

Usage:
  python execution/train_model.py
  python execution/train_model.py --epochs 100 --hidden-size 128
"""

import os
import time
import numpy as np
import pandas as pd
import tyro
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


TORCH_AVAILABLE = True
DATASET_PATH = os.path.join(os.path.dirname(__file__), '..', '.tmp', 'flight_dataset.csv')
MODEL_PATH   = os.path.join(os.path.dirname(__file__), '..', '.tmp', 'rollout_model.pkl')

FEATURE_COLS = [
    "pos_x", "pos_y", "pos_z",
    "vel_x", "vel_y", "vel_z", "speed",
    "dx1", "dy1", "dz1", "dist1",
    "dx2", "dy2", "dz2", "dist2",
    "dist_target",
]
LABEL_COL = "collision_step"
ROLLOUT_HORIZON = 100  # steps


# PyTorch MLP

class RolloutMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# Training

def train_torch(X_train, y_train, X_val, y_val, hidden_size, epochs, lr, batch_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training with PyTorch on {device}")

    X_train_t  = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_t  = torch.tensor(y_train, dtype=torch.float32, device=device)
    X_val_t    = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t    = torch.tensor(y_val, dtype=torch.float32, device=device)

    ds = TensorDataset(X_train_t, y_train_t)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model   = RolloutMLP(X_train.shape[1], hidden_size).to(device)
    opt     = torch.optim.Adam(model.parameters(), lr=lr)
    sched   = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)
    loss_fn = nn.MSELoss()

    best_val_mae = float("inf")
    best_state   = None

    for epoch in range(1, epochs + 1):
        model.train()
        for x_batch, y_batch in dl:
            pred = model(x_batch)
            loss = loss_fn(pred, y_batch)
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t).cpu().numpy()
            val_mae  = mean_absolute_error(y_val, val_pred)

        sched.step(val_mae)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:>4}/{epochs}  val_MAE={val_mae:.2f} steps  "
                  f"best={best_val_mae:.2f}")

    model.load_state_dict(best_state)
    return model.cpu(), best_val_mae


# Evaluation helpers

def evaluate_skip_accuracy(y_true, y_pred, threshold=90):
    """
    Metrics
    """
    true_skip = y_true >= threshold
    pred_skip = y_pred >= threshold
    tp = np.sum( true_skip &  pred_skip)
    tn = np.sum(~true_skip & ~pred_skip)
    fp = np.sum(~true_skip &  pred_skip)
    fn = np.sum( true_skip & ~pred_skip)
    print(f"\n  Skip-or-not accuracy (threshold={threshold} steps):")
    print(f"    TP (correct skip)    : {tp:>6}")
    print(f"    TN (correct rollout) : {tn:>6}")
    print(f"    FP (wrong skip)      : {fp:>6}")
    print(f"    FN (unnecessary run) : {fn:>6}")
    prec = tp / (tp + fp + 1e-9)
    rec  = tp / (tp + fn + 1e-9)
    print(f"    Precision={prec:.3f}  Recall={rec:.3f}")


# Main

def main(
    epochs: int = 80,
    hidden_size: int = 64,
    lr: float = 1e-3,
    batch_size: int = 512,
    test_size: float = 0.2,
) -> None:
    """Train MLP to predict rollout depth (collision_step)."""

    print(f"Loading dataset from {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH)
    print(f"  Rows: {len(df)}  Episodes: {df['episode'].nunique()}")
    print(f"  Label distribution:")
    print(f"    collision (step < 100): {(df[LABEL_COL] < ROLLOUT_HORIZON).sum()} "
          f"({100*(df[LABEL_COL] < ROLLOUT_HORIZON).mean():.1f}%)")
    print(f"    no collision (step=100): {(df[LABEL_COL] == ROLLOUT_HORIZON).sum()} "
          f"({100*(df[LABEL_COL] == ROLLOUT_HORIZON).mean():.1f}%)")

    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df[LABEL_COL].values.astype(np.float32)
    y_norm = y / ROLLOUT_HORIZON

    X_train, X_val, y_train, y_val = train_test_split(X, y_norm, test_size=test_size, random_state=42)

    scaler = StandardScaler()
    X_train  = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    print(f"\nTrain: {len(X_train)}  Val: {len(X_val)}")

    t0 = time.time()
    model, val_mae_norm = train_torch(
        X_train, y_train.astype(np.float32),
        X_val, y_val.astype(np.float32),
        hidden_size, 
        epochs, 
        lr, 
        batch_size
    )

    # Convert MAE back to steps
    val_mae_steps = val_mae_norm * ROLLOUT_HORIZON
    print(f"\nTraining complete in {time.time()-t0:.1f}s")
    print(f"Validation MAE: {val_mae_steps:.2f} steps")

    # Evaluate skip accuracy
    if TORCH_AVAILABLE:
        import torch
        with torch.no_grad():
            preds_norm = model(torch.tensor(X_val, dtype=torch.float32)).numpy()
    else:
        preds_norm = model.predict(X_val)

    preds_steps = np.clip(preds_norm * ROLLOUT_HORIZON, 0, ROLLOUT_HORIZON)
    y_val_steps = y_val * ROLLOUT_HORIZON
    evaluate_skip_accuracy(y_val_steps, preds_steps, threshold=90)

    # Save model + scaler
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    payload = {
        "scaler": scaler,
        "model_state_dict": model.state_dict(),
        "input_dim": X_train.shape[1],
        "hidden_size": hidden_size,
        "feature_cols": FEATURE_COLS,
        "rollout_horizon": ROLLOUT_HORIZON,
        "val_mae_steps": val_mae_steps,
        "torch_available": True,
    }
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(payload, f)
    print(f"\nModel saved to: {MODEL_PATH}")


if __name__ == '__main__':
    tyro.cli(main)
