import argparse
import json
import math
import os
import random
import re
from bisect import bisect_right
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


FEATURE_FILE = "charge_features.csv"
SMOOTH_SOH_FILE = "SOH_smooth.csv"
RAW_SOH_FILE = "SOH.csv"


@dataclass
class Config:
    data_dir: str = "../data2_features"
    window_size: int = 32
    train_vehicle_count: int = 10
    val_vehicle_count: int = 2
    test_vehicle_count: int = 4

    batch_size: int = 64
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip: float = 5.0
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    huber_delta: float = 0.01

    num_workers: int = 0
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir: str = "outputs_data2_lstm_simple"
    plot_dpi: int = 180
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.0


class StandardScaler:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float32)
        self.mean = np.mean(x, axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
        self.std = np.std(x, axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
        self.std[self.std < 1e-8] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((np.asarray(x, dtype=np.float32) - self.mean) / self.std).astype(np.float32)

    def state_dict(self):
        return {"mean": self.mean, "std": self.std}


class MinMaxScaler:
    def __init__(self):
        self.min = None
        self.max = None

    def fit(self, y: np.ndarray):
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        if y.size == 0:
            raise ValueError("MinMaxScaler.fit 收到空标签。")
        self.min = np.array([np.min(y)], dtype=np.float32)
        self.max = np.array([np.max(y)], dtype=np.float32)
        return self

    @property
    def denom(self) -> np.ndarray:
        return np.maximum(self.max - self.min, 1e-8)

    def transform(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        return ((y - self.min[0]) / self.denom[0]).astype(np.float32)

    def state_dict(self):
        return {"min": self.min, "max": self.max}


class LSTMSOHRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=max(1, num_layers),
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"LSTMSOHRegressor 期望输入 [B, T, C]，实际得到 {tuple(x.shape)}")
        h, _ = self.lstm(self.input_norm(x))
        attn = torch.softmax(self.attn(h), dim=1)
        pooled = torch.sum(attn * h, dim=1)
        last_state = h[:, -1, :]
        return self.head(torch.cat([pooled, last_state], dim=-1))


class SOHWindowDataset(Dataset):
    def __init__(self, vehicle_items: Sequence[Dict], window_size: int):
        self.window_size = int(window_size)
        self.vehicle_items = []
        self.lengths = []
        for item in vehicle_items:
            x = torch.from_numpy(np.asarray(item["x"], dtype=np.float32))
            y = torch.from_numpy(np.asarray(item["y"], dtype=np.float32))
            smooth_y = torch.from_numpy(np.asarray(item["smooth_y_orig"], dtype=np.float32))
            raw_y = torch.from_numpy(np.asarray(item["raw_y"], dtype=np.float32))
            num_samples = int(y.numel())
            if num_samples <= 0:
                continue
            self.vehicle_items.append(
                {
                    "vehicle_name": item["vehicle_name"],
                    "x": x,
                    "y": y,
                    "smooth_y_orig": smooth_y,
                    "raw_y": raw_y,
                    "label_min": float(item["label_min"]),
                    "label_max": float(item["label_max"]),
                    "num_samples": num_samples,
                }
            )
            self.lengths.append(num_samples)
        self.cum_lengths = np.cumsum(self.lengths, dtype=np.int64) if self.lengths else np.empty((0,), dtype=np.int64)
        self.cum_lengths_list = self.cum_lengths.tolist()
        self.length = int(self.cum_lengths[-1]) if len(self.cum_lengths) > 0 else 0

    def __len__(self):
        return self.length

    def __getitem__(self, idx: int):
        if idx < 0 or idx >= self.length:
            raise IndexError(idx)
        vehicle_pos = bisect_right(self.cum_lengths_list, idx)
        start_offset = 0 if vehicle_pos == 0 else int(self.cum_lengths[vehicle_pos - 1])
        local_idx = idx - start_offset
        item = self.vehicle_items[vehicle_pos]
        end_idx = local_idx + self.window_size
        return {
            "x": item["x"][local_idx:end_idx],
            "y": item["y"][local_idx].view(1),
            "orig_y": item["smooth_y_orig"][local_idx].view(1),
            "raw_y": item["raw_y"][local_idx].view(1),
            "label_min": torch.tensor([item["label_min"]], dtype=torch.float32),
            "label_max": torch.tensor([item["label_max"]], dtype=torch.float32),
            "sample_index": torch.tensor([local_idx + self.window_size], dtype=torch.int64),
        }


def parse_args() -> Config:
    default = Config()
    parser = argparse.ArgumentParser(description="Dataset2 LSTM SOH 预测：32窗口充电特征 -> 窗口最后样本 smooth SOH")
    for field_name, value in asdict(default).items():
        arg_type = type(value)
        if isinstance(value, bool):
            arg_type = int
        parser.add_argument(f"--{field_name}", type=arg_type, default=value)
    args = vars(parser.parse_args())
    args["device"] = str(args["device"])
    return Config(**args)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_vehicle_number(name: str) -> int:
    match = re.search(r"Vehicle\s*(\d+)", name)
    return int(match.group(1)) if match else 10 ** 9


def get_vehicle_dirs(data_dir: str) -> List[str]:
    vehicle_dirs = []
    for item in os.listdir(data_dir):
        full_path = os.path.join(data_dir, item)
        if os.path.isdir(full_path) and re.match(r"^Vehicle\s*\d+$", item):
            vehicle_dirs.append(full_path)
    vehicle_dirs.sort(key=lambda p: get_vehicle_number(os.path.basename(p)))
    return vehicle_dirs


def sanitize_array(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    arr[~np.isfinite(arr)] = np.nan
    if np.isnan(arr).any():
        col_mean = np.nanmean(arr, axis=0)
        col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
        inds = np.where(np.isnan(arr))
        arr[inds] = np.take(col_mean, inds[1])
    return arr.astype(np.float32)


def read_csv_array(csv_path: str) -> np.ndarray:
    return sanitize_array(pd.read_csv(csv_path).values)


def load_vehicle_data(vehicle_dir: str) -> Dict[str, np.ndarray]:
    x = read_csv_array(os.path.join(vehicle_dir, FEATURE_FILE))
    smooth = read_csv_array(os.path.join(vehicle_dir, SMOOTH_SOH_FILE)).reshape(-1)
    raw = read_csv_array(os.path.join(vehicle_dir, RAW_SOH_FILE)).reshape(-1)
    if x.shape[0] != smooth.shape[0] or x.shape[0] != raw.shape[0]:
        raise ValueError(f"{vehicle_dir} 中特征、SOH_smooth.csv、SOH.csv 行数不一致。")
    return {"x": x, "soh_smooth": smooth.astype(np.float32), "soh_raw": raw.astype(np.float32)}


def trim_target_by_window(target: np.ndarray, window_size: int) -> np.ndarray:
    target = np.asarray(target, dtype=np.float32).reshape(-1)
    if target.size < window_size:
        return target[:0]
    return target[window_size - 1 :].astype(np.float32)


def build_processed_cache(vehicle_dirs: Sequence[str], cfg: Config):
    raw_cache = {vehicle_dir: load_vehicle_data(vehicle_dir) for vehicle_dir in vehicle_dirs}
    feature_scalers = {}
    label_scalers = {}
    processed = {}

    for vehicle_dir in vehicle_dirs:
        vehicle = raw_cache[vehicle_dir]
        feature_scaler = StandardScaler().fit(vehicle["x"])
        smooth_y = trim_target_by_window(vehicle["soh_smooth"], cfg.window_size)
        raw_y = trim_target_by_window(vehicle["soh_raw"], cfg.window_size)
        if smooth_y.size == 0:
            print(f"[Warning] {os.path.basename(vehicle_dir)} 样本不足 window_size={cfg.window_size}，已跳过。")
            continue

        label_scaler = MinMaxScaler().fit(smooth_y)
        x_scaled = feature_scaler.transform(vehicle["x"])
        y_norm = label_scaler.transform(smooth_y)

        feature_scalers[vehicle_dir] = feature_scaler
        label_scalers[vehicle_dir] = label_scaler
        processed[vehicle_dir] = {
            "vehicle_name": os.path.basename(vehicle_dir),
            "x": np.ascontiguousarray(x_scaled, dtype=np.float32),
            "y": np.ascontiguousarray(y_norm, dtype=np.float32),
            "smooth_y_orig": np.ascontiguousarray(smooth_y, dtype=np.float32),
            "raw_y": np.ascontiguousarray(raw_y, dtype=np.float32),
            "sample_index": np.arange(cfg.window_size, cfg.window_size + smooth_y.size, dtype=np.int64),
            "label_min": float(label_scaler.min[0]),
            "label_max": float(label_scaler.max[0]),
            "num_samples": int(smooth_y.size),
        }

    return processed, feature_scalers, label_scalers


def collect_vehicle_items(vehicle_dirs: Sequence[str], processed: Dict[str, Dict]) -> List[Dict]:
    return [processed[p] for p in vehicle_dirs if p in processed and processed[p]["num_samples"] > 0]


def make_loader(vehicle_dirs: Sequence[str], processed: Dict[str, Dict], cfg: Config, shuffle: bool, pin_memory: bool):
    dataset = SOHWindowDataset(collect_vehicle_items(vehicle_dirs, processed), cfg.window_size)
    if len(dataset) == 0:
        raise ValueError("DataLoader 中没有可用样本。")
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return dataset, loader


def make_vehicle_loader_cache(vehicle_dirs: Sequence[str], processed: Dict[str, Dict], cfg: Config, pin_memory: bool):
    cache = {}
    total_samples = 0
    for vehicle_dir in vehicle_dirs:
        if vehicle_dir not in processed:
            continue
        dataset = SOHWindowDataset([processed[vehicle_dir]], cfg.window_size)
        if len(dataset) == 0:
            continue
        loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin_memory)
        cache[vehicle_dir] = {"loader": loader, "item": processed[vehicle_dir]}
        total_samples += len(dataset)
    return cache, total_samples


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    non_blocking = device.type == "cuda"
    return {k: v.to(device, non_blocking=non_blocking) for k, v in batch.items()}


def align_prediction_and_target(pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if pred.shape == target.shape:
        return pred, target
    if pred.numel() == target.numel():
        return pred.reshape_as(target), target
    raise ValueError(f"模型输出与标签 shape 不匹配：pred={tuple(pred.shape)}, target={tuple(target.shape)}")


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, criterion: nn.Module, device: torch.device, cfg: Config) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        pred = model(batch["x"])
        pred, target = align_prediction_and_target(pred, batch["y"])
        loss = criterion(pred, target)
        loss.backward()
        if cfg.grad_clip is not None and cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        batch_size = target.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    preds = []
    targets = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        pred = model(batch["x"])
        pred, _ = align_prediction_and_target(pred, batch["y"])
        denom = torch.clamp(batch["label_max"] - batch["label_min"], min=1e-8)
        pred_denorm = pred * denom + batch["label_min"]
        preds.append(pred_denorm.detach().cpu().reshape(-1).numpy())
        targets.append(batch["orig_y"].detach().cpu().reshape(-1).numpy())
    preds = np.concatenate(preds, axis=0).astype(np.float32)
    targets = np.concatenate(targets, axis=0).astype(np.float32)
    return float(np.mean(np.abs(preds - targets))), float(np.sqrt(np.mean((preds - targets) ** 2)))


@torch.no_grad()
def predict_vehicle(model: nn.Module, loader: DataLoader, item: Dict, device: torch.device):
    model.eval()
    preds = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        pred = model(batch["x"])
        denom = torch.clamp(batch["label_max"] - batch["label_min"], min=1e-8)
        pred_denorm = pred * denom + batch["label_min"]
        preds.append(pred_denorm.detach().cpu().reshape(-1).numpy())
    pred_soh = np.concatenate(preds, axis=0).astype(np.float32)
    return {
        "vehicle_name": item["vehicle_name"],
        "sample_index": item["sample_index"],
        "raw_soh": item["raw_y"],
        "smooth_soh": item["smooth_y_orig"],
        "pred_soh": pred_soh,
    }


@torch.no_grad()
def evaluate_vehicle_cache(model: nn.Module, vehicle_cache: Dict[str, Dict], device: torch.device):
    all_preds = []
    all_targets = []
    vehicle_results = []
    for _, bundle in vehicle_cache.items():
        result = predict_vehicle(model, bundle["loader"], bundle["item"], device)
        smooth = np.asarray(result["smooth_soh"], dtype=np.float32)
        pred = np.asarray(result["pred_soh"], dtype=np.float32)
        result["mae"] = float(np.mean(np.abs(pred - smooth)))
        result["rmse"] = float(np.sqrt(np.mean((pred - smooth) ** 2)))
        vehicle_results.append(result)
        all_preds.append(pred)
        all_targets.append(smooth)
    if not vehicle_results:
        raise ValueError("没有可评估的车辆。")
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    return float(np.mean(np.abs(all_preds - all_targets))), float(np.sqrt(np.mean((all_preds - all_targets) ** 2))), vehicle_results


def plot_vehicle_result(item: Dict, save_dir: str, dpi: int) -> str:
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{item['vehicle_name']}.png")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(item["sample_index"], item["raw_soh"], linewidth=1.2, alpha=0.65, label="Raw SOH")
    ax.plot(item["sample_index"], item["smooth_soh"], linewidth=1.8, label="Smooth SOH")
    ax.plot(item["sample_index"], item["pred_soh"], linewidth=2.0, linestyle="--", label="Pred SOH")
    ax.set_title(f"{item['vehicle_name']} SOH Curves\nMAE={item['mae']:.4f}, RMSE={item['rmse']:.4f}")
    ax.set_xlabel("Sample Index (1-based)")
    ax.set_ylabel("SOH")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def save_results(cfg: Config, model: nn.Module, input_dim: int, feature_scalers: Dict, label_scalers: Dict, vehicle_results: Sequence[Dict], best_val_mae: float, best_val_rmse: float, test_mae: float, test_rmse: float):
    os.makedirs(cfg.save_dir, exist_ok=True)
    prediction_dir = os.path.join(cfg.save_dir, "test_predictions_by_vehicle")
    plot_dir = os.path.join(cfg.save_dir, "test_plots_by_vehicle")
    os.makedirs(prediction_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    records = []
    prediction_files = []
    plot_files = []
    for item in vehicle_results:
        csv_path = os.path.join(prediction_dir, f"{item['vehicle_name']}.csv")
        pd.DataFrame(
            {
                "raw_soh": item["raw_soh"],
                "smooth_soh": item["smooth_soh"],
                "pred_soh": item["pred_soh"],
                "sample_index": item["sample_index"],
            }
        ).to_csv(csv_path, index=False)
        plot_path = plot_vehicle_result(item, plot_dir, cfg.plot_dpi)
        records.append(
            {
                "vehicle_name": item["vehicle_name"],
                "mae": item["mae"],
                "rmse": item["rmse"],
                "prediction_csv": csv_path,
                "plot_png": plot_path,
            }
        )
        prediction_files.append(csv_path)
        plot_files.append(plot_path)

    checkpoint_path = os.path.join(cfg.save_dir, "best_model.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": asdict(cfg),
            "input_dim": input_dim,
            "feature_scalers": {k: v.state_dict() for k, v in feature_scalers.items()},
            "label_scalers": {k: v.state_dict() for k, v in label_scalers.items()},
            "best_val_mae": best_val_mae,
            "best_val_rmse": best_val_rmse,
        },
        checkpoint_path,
    )
    config_path = os.path.join(cfg.save_dir, "run_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)
    metrics_path = os.path.join(cfg.save_dir, "test_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_val_mae": best_val_mae,
                "best_val_rmse": best_val_rmse,
                "test_mae": test_mae,
                "test_rmse": test_rmse,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    vehicle_metrics_path = os.path.join(cfg.save_dir, "test_metrics_by_vehicle.csv")
    pd.DataFrame(records).to_csv(vehicle_metrics_path, index=False)
    return prediction_files, plot_files, checkpoint_path, config_path, metrics_path, vehicle_metrics_path


def run_experiment(cfg: Config):
    set_seed(cfg.seed)
    os.makedirs(cfg.save_dir, exist_ok=True)
    vehicle_dirs = get_vehicle_dirs(cfg.data_dir)
    min_required = cfg.train_vehicle_count + cfg.val_vehicle_count + cfg.test_vehicle_count
    if len(vehicle_dirs) < min_required:
        raise ValueError(f"Vehicle 目录数量至少需要 {min_required}，当前只有 {len(vehicle_dirs)}。")

    train_dirs = vehicle_dirs[:cfg.train_vehicle_count]
    val_dirs = vehicle_dirs[cfg.train_vehicle_count:cfg.train_vehicle_count + cfg.val_vehicle_count]
    test_dirs = vehicle_dirs[-cfg.test_vehicle_count:]

    print("=" * 96)
    print("模型: LSTM")
    print("输入: data2_features/Vehicle */charge_features.csv 的 32窗口序列")
    print("标签: 32窗口最后一个样本的 SOH_smooth.csv")
    print("训练车辆:", [os.path.basename(p) for p in train_dirs])
    print("验证车辆:", [os.path.basename(p) for p in val_dirs])
    print("测试车辆:", [os.path.basename(p) for p in test_dirs])
    print("=" * 96)

    processed, feature_scalers, label_scalers = build_processed_cache(vehicle_dirs, cfg)
    input_dim = int(next(iter(processed.values()))["x"].shape[1])
    device = torch.device(cfg.device)
    pin_memory = device.type == "cuda"

    train_dataset, train_loader = make_loader(train_dirs, processed, cfg, shuffle=True, pin_memory=pin_memory)
    val_dataset, val_loader = make_loader(val_dirs, processed, cfg, shuffle=False, pin_memory=pin_memory)
    test_cache, test_samples = make_vehicle_loader_cache(test_dirs, processed, cfg, pin_memory=pin_memory)
    if len(test_cache) == 0:
        raise ValueError("测试集中没有可用样本。")

    model = LSTMSOHRegressor(input_dim=input_dim, hidden_dim=cfg.hidden_dim, num_layers=cfg.num_layers, dropout=cfg.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))
    criterion = nn.HuberLoss(delta=cfg.huber_delta)

    best_val_mae = math.inf
    best_val_rmse = math.inf
    best_state = None
    no_improve_count = 0

    print(f"训练样本数: {len(train_dataset)}")
    print(f"验证样本数: {len(val_dataset)}")
    print(f"测试样本数: {test_samples}")
    print(f"输入特征维度: {input_dim}")
    print(f"模型运行设备: {device}")
    print("-" * 96)

    for epoch in range(1, cfg.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, cfg)
        scheduler.step()
        val_mae, val_rmse = evaluate_loader(model, val_loader, device)
        improved = val_mae < (best_val_mae - cfg.early_stopping_min_delta)
        if improved:
            best_val_mae = val_mae
            best_val_rmse = val_rmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve_count = 0
        else:
            no_improve_count += 1

        if epoch == 1 or epoch % 10 == 0 or epoch == cfg.epochs or improved:
            print(
                f"Epoch [{epoch:03d}/{cfg.epochs:03d}] "
                f"Loss={train_loss:.6f} "
                f"ValMAE={val_mae:.6f} "
                f"ValRMSE={val_rmse:.6f} "
                f"LR={optimizer.param_groups[0]['lr']:.8f} "
                f"NoImprove={no_improve_count}/{cfg.early_stopping_patience}"
            )

        if no_improve_count >= cfg.early_stopping_patience:
            print(f"Early stopping at epoch {epoch}. Best Val MAE={best_val_mae:.6f}, Best Val RMSE={best_val_rmse:.6f}")
            break

    if best_state is None:
        raise RuntimeError("训练过程中未得到可保存的最优模型。")

    model.load_state_dict(best_state)
    test_mae, test_rmse, vehicle_results = evaluate_vehicle_cache(model, test_cache, device)
    print("-" * 96)
    print(f"Best Val MAE : {best_val_mae:.6f}")
    print(f"Best Val RMSE: {best_val_rmse:.6f}")
    print(f"Test MAE     : {test_mae:.6f}")
    print(f"Test RMSE    : {test_rmse:.6f}")
    print("-" * 96)

    saved = save_results(cfg, model, input_dim, feature_scalers, label_scalers, vehicle_results, best_val_mae, best_val_rmse, test_mae, test_rmse)
    print("按 Vehicle 保存的测试预测文件:")
    for path in saved[0]:
        print("  ", path)
    print("按 Vehicle 保存的测试曲线图:")
    for path in saved[1]:
        print("  ", path)
    print(f"模型权重已保存到: {saved[2]}")
    print(f"运行配置已保存到: {saved[3]}")
    print(f"测试指标已保存到: {saved[4]}")
    print(f"按 Vehicle 保存的测试指标表: {saved[5]}")


def main():
    run_experiment(parse_args())


if __name__ == "__main__":
    main()
