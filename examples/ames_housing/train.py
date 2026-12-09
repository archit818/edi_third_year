"""
Distributed Ames Housing Price Prediction using DistriGrid.
Preprocesses AmesHousing.csv strictly on the Master laptop, streams mini-batches
in memory over WebSockets to a remote worker GPU, saves checkpoints to Master disk,
and evaluates the trained best.pt checkpoint on the held-out 20% test split.
"""
import argparse
import csv
import time
from pathlib import Path
from typing import Tuple, List, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from distri_grid.sdk import DistriTrainer
from examples.ames_housing.model import AmesPriceNet


DEFAULT_CSV = Path(__file__).resolve().parent / "AmesHousing.csv"


def load_ames_housing(
    csv_path: Path,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Loads, splits, imputes, one-hot encodes, and normalizes AmesHousing.csv."""
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        raise ValueError(f"No rows found in {csv_path}")

    drop_cols = {"Order", "PID", "SalePrice"}
    feature_cols = [c for c in rows[0].keys() if c not in drop_cols]

    # Identify numeric vs categorical columns
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    for col in feature_cols:
        is_num = True
        saw_value = False
        for r in rows:
            val = (r.get(col) or "").strip()
            if val in ("", "NA", "NaN", "None"):
                continue
            saw_value = True
            try:
                float(val)
            except ValueError:
                is_num = False
                break
        if is_num and saw_value:
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    # Shuffle & split indices deterministically
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(rows))
    split = int(len(rows) * (1.0 - test_ratio))
    train_idx, test_idx = indices[:split], indices[split:]

    # Parse numeric features using train medians & means/stds
    num_raw = np.full((len(rows), len(numeric_cols)), np.nan, dtype=np.float32)
    for j, col in enumerate(numeric_cols):
        for i, r in enumerate(rows):
            val = (r.get(col) or "").strip()
            if val not in ("", "NA", "NaN", "None"):
                num_raw[i, j] = float(val)

    train_medians = np.nanmedian(num_raw[train_idx], axis=0)
    train_medians = np.where(np.isnan(train_medians), 0.0, train_medians)
    for j in range(len(numeric_cols)):
        mask = np.isnan(num_raw[:, j])
        num_raw[mask, j] = train_medians[j]

    mean = num_raw[train_idx].mean(axis=0)
    std = num_raw[train_idx].std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    num_norm = (num_raw - mean) / std

    # One-hot encode categoricals using categories discovered in train split
    cat_vocab: Dict[str, Dict[str, int]] = {}
    total_cat_dims = 0
    for col in categorical_cols:
        cats = sorted({(rows[i].get(col) or "").strip() or "NA" for i in train_idx})
        cat_vocab[col] = {cat: idx for idx, cat in enumerate(cats)}
        total_cat_dims += len(cats)

    cat_mat = np.zeros((len(rows), total_cat_dims), dtype=np.float32)
    offset = 0
    for col in categorical_cols:
        vocab = cat_vocab[col]
        for i, r in enumerate(rows):
            val = (r.get(col) or "").strip() or "NA"
            idx = vocab.get(val)
            if idx is not None:
                cat_mat[i, offset + idx] = 1.0
        offset += len(vocab)

    X_all = np.hstack([num_norm, cat_mat]).astype(np.float32)
    y_log = np.array([np.log1p(float(r["SalePrice"])) for r in rows], dtype=np.float32)
    y_mean = float(y_log[train_idx].mean())
    y_std = float(y_log[train_idx].std()) or 1.0
    y_norm = ((y_log - y_mean) / y_std).reshape(-1, 1)

    return (
        torch.from_numpy(X_all[train_idx]),
        torch.from_numpy(y_norm[train_idx]),
        torch.from_numpy(X_all[test_idx]),
        torch.from_numpy(y_log[test_idx]),
        y_mean,
        y_std,
    )


def evaluate_checkpoint(job_id: str, input_dim: int, X_test: torch.Tensor, y_test_log: torch.Tensor, y_mean: float, y_std: float):
    ckpt_path = Path("checkpoints") / job_id / "best.pt"
    if not ckpt_path.exists():
        ckpt_path = Path("checkpoints") / job_id / "latest.pt"
    if not ckpt_path.exists():
        print(f"Warning: no checkpoint found in checkpoints/{job_id}/")
        return

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = AmesPriceNet(input_dim=input_dim)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    with torch.no_grad():
        pred_norm = model(X_test).squeeze(1).numpy()

    pred_log = pred_norm * y_std + y_mean
    actual_log = y_test_log.numpy()

    log_rmse = float(np.sqrt(np.mean((pred_log - actual_log) ** 2)))
    pred_dollars = np.expm1(pred_log)
    actual_dollars = np.expm1(actual_log)
    mae_dollars = float(np.mean(np.abs(pred_dollars - actual_dollars)))
    rmse_dollars = float(np.sqrt(np.mean((pred_dollars - actual_dollars) ** 2)))
    ss_res = np.sum((actual_log - pred_log) ** 2)
    ss_tot = np.sum((actual_log - np.mean(actual_log)) ** 2)
    r2 = float(1.0 - ss_res / ss_tot)

    print("\n=== Test Split Evaluation (Held-out 20% on Master) ===")
    print(f"Checkpoint : {ckpt_path}")
    print(f"Log-RMSE   : {log_rmse:.4f}")
    print(f"R^2 (log)  : {r2:.4f}")
    print(f"MAE ($)    : ${mae_dollars:,.0f}")
    print(f"RMSE ($)   : ${rmse_dollars:,.0f}")
    print("\nSample Predictions vs Actual:")
    for i in range(min(5, len(actual_dollars))):
        print(f"  House #{i+1}: Predicted ${pred_dollars[i]:,.0f}  |  Actual ${actual_dollars[i]:,.0f}")


def main():
    parser = argparse.ArgumentParser(description="Train Ames Housing regression model on DistriGrid cluster")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Path to AmesHousing.csv")
    parser.add_argument("--server", default="http://localhost:8000", help="Master server URL")
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=0.002, help="Learning rate")
    parser.add_argument("--worker", default=None, help="Optional target worker name or ID")
    args = parser.parse_args()

    print("=== DistriGrid: Ames Housing Distributed Regression ===")
    X_train, y_train, X_test, y_test_log, y_mean, y_std = load_ames_housing(args.csv)
    input_dim = X_train.shape[1]
    print(f"Loaded {args.csv.name}: train={X_train.shape}, test={X_test.shape} (zero-disk streamed to worker)")

    dataloader = DataLoader(TensorDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True)
    job_id = f"ames_housing_{int(time.time())}"
    trainer = DistriTrainer(master_url=args.server)

    last_log = {"step": -1, "t": 0.0}

    def on_progress(job_data, total_steps):
        now = time.time()
        cur = (job_data.get("current_epoch", 0) * len(dataloader)) + job_data.get("current_step", 0)
        if cur != last_log["step"] and (now - last_log["t"] >= 0.8 or cur >= (total_steps or 0)):
            last_log["step"] = cur
            last_log["t"] = now
            loss = job_data.get("latest_loss")
            gpu = job_data.get("gpu_util_percent")
            bs = job_data.get("effective_batch_size")
            print(
                f"  Epoch {job_data.get('current_epoch', 0)+1:02d}/{args.epochs} "
                f"| Step {job_data.get('current_step', 0):02d}/{len(dataloader)} "
                f"| MSE Loss: {f'{loss:.4f}' if loss is not None else '--'} "
                f"| GPU: {f'{gpu:.0f}%' if gpu is not None else '--'} "
                f"| BS: {bs or args.batch_size}"
            )

    print(f"Submitting job '{job_id}' to {args.server}...")
    job_info = trainer.fit(
        model_class=AmesPriceNet,
        dataloader=dataloader,
        epochs=args.epochs,
        lr=args.lr,
        optimizer="AdamW",
        loss_fn="MSELoss",
        job_id=job_id,
        checkpoint_interval_steps=100,
        model_kwargs={"input_dim": input_dim},
        target_worker=args.worker,
        wait=True,
        on_progress=on_progress,
    )
    print(f"Training finished! State: {job_info.get('state')} | Final Loss: {job_info.get('latest_loss')}")
    evaluate_checkpoint(job_id, input_dim, X_test, y_test_log, y_mean, y_std)


if __name__ == "__main__":
    main()
