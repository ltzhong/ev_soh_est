import os
import re
import math
import json
import argparse
import random
from dataclasses import dataclass, asdict
from bisect import bisect_right
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model import MultiBranchSOHModel


BRANCH_TO_FILE = {
    "charge": "charge_features.csv",
    "discharge": "discharge_features.csv",
}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class StandardScaler:
    """单车标准化：x_norm = (x - mean) / std"""

    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError(f"StandardScaler.fit 期望二维输入，实际得到 {tuple(x.shape)}")
        self.mean = np.mean(x, axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
        self.std = np.std(x, axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
        self.std[self.std < 1e-8] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        return (x - self.mean) / self.std

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        return x * self.std + self.mean

    def state_dict(self):
        return {"mean": self.mean, "std": self.std}

    def load_state_dict(self, state_dict):
        self.mean = state_dict["mean"]
        self.std = state_dict["std"]


class MinMaxScaler:
    """单车标签 0-1 归一化，预测保存/评估时再执行反归一化。"""

    def __init__(self):
        self.min = None
        self.max = None

    def fit(self, y: np.ndarray):
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        if y.size == 0:
            raise ValueError("MinMaxScaler.fit 没有标签可用于拟合。")
        self.min = np.array([np.min(y)], dtype=np.float32)
        self.max = np.array([np.max(y)], dtype=np.float32)
        return self

    @property
    def denom(self) -> np.ndarray:
        if self.min is None or self.max is None:
            raise RuntimeError("MinMaxScaler 尚未拟合。")
        return np.maximum(self.max - self.min, 1e-8)

    def transform(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        return ((y - self.min[0]) / self.denom[0]).astype(np.float32)

    def inverse_transform(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float32)
        return y * self.denom.astype(np.float32) + self.min.astype(np.float32)

    def state_dict(self):
        return {"min": self.min, "max": self.max}

    def load_state_dict(self, state_dict):
        self.min = np.asarray(state_dict["min"], dtype=np.float32)
        self.max = np.asarray(state_dict["max"], dtype=np.float32)


@dataclass
class Config:
    data_dir: str = "../data1_features"
    use_charge: bool = True
    use_discharge: bool = True  # False

    window_size: int = 16
    train_vehicle_count: int = 10
    val_vehicle_count: int = 2
    test_vehicle_count: int = 4

    batch_size: int = 128
    epochs: int = 100
    lr: float = 5e-4
    weight_decay: float = 1e-5
    grad_clip: float = 5.0

    branch_hidden_dim: int = 128
    fusion_dim: int = 128
    tcn_levels: int = 3
    tcn_kernel_size: int = 3
    kan_hidden_dim: int = 128
    kan_grid_size: int = 8

    point_loss: str = "huber"  # huber | mse
    huber_delta: float = 0.01
    point_loss_weight: float = 1.0
    slope_loss_weight: float = 0.1

    num_workers: int = 0
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir: str = "outputs_data1_16"
    plot_dpi: int = 180

    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.0


def parse_args() -> Config:
    default_cfg = Config()
    parser = argparse.ArgumentParser(description="SOH 序列预测训练脚本（点值损失 + 窗口斜率约束损失 + 自适应掩码加权融合）")

    parser.add_argument("--data_dir", type=str, default=default_cfg.data_dir)
    parser.add_argument("--use_charge", type=int, choices=[0, 1], default=int(default_cfg.use_charge))
    parser.add_argument("--use_discharge", type=int, choices=[0, 1], default=int(default_cfg.use_discharge))

    parser.add_argument("--window_size", type=int, default=default_cfg.window_size)
    parser.add_argument("--train_vehicle_count", type=int, default=default_cfg.train_vehicle_count)
    parser.add_argument("--val_vehicle_count", type=int, default=default_cfg.val_vehicle_count)

    parser.add_argument("--batch_size", type=int, default=default_cfg.batch_size)
    parser.add_argument("--epochs", type=int, default=default_cfg.epochs)
    parser.add_argument("--lr", type=float, default=default_cfg.lr)
    parser.add_argument("--weight_decay", type=float, default=default_cfg.weight_decay)
    parser.add_argument("--grad_clip", type=float, default=default_cfg.grad_clip)

    parser.add_argument("--branch_hidden_dim", type=int, default=default_cfg.branch_hidden_dim)
    parser.add_argument("--fusion_dim", type=int, default=default_cfg.fusion_dim)
    parser.add_argument("--tcn_levels", type=int, default=default_cfg.tcn_levels)
    parser.add_argument("--tcn_kernel_size", type=int, default=default_cfg.tcn_kernel_size)
    parser.add_argument("--kan_hidden_dim", type=int, default=default_cfg.kan_hidden_dim)
    parser.add_argument("--kan_grid_size", type=int, default=default_cfg.kan_grid_size)

    parser.add_argument("--point_loss", type=str, choices=["huber", "mse"], default=default_cfg.point_loss)
    parser.add_argument("--huber_delta", type=float, default=default_cfg.huber_delta)
    parser.add_argument("--point_loss_weight", type=float, default=default_cfg.point_loss_weight)
    parser.add_argument("--slope_loss_weight", type=float, default=default_cfg.slope_loss_weight)

    parser.add_argument("--num_workers", type=int, default=default_cfg.num_workers)
    parser.add_argument("--seed", type=int, default=default_cfg.seed)
    parser.add_argument("--device", type=str, default=default_cfg.device)
    parser.add_argument("--save_dir", type=str, default=default_cfg.save_dir)
    parser.add_argument("--plot_dpi", type=int, default=default_cfg.plot_dpi)
    parser.add_argument("--early_stopping_patience", type=int, default=default_cfg.early_stopping_patience)
    parser.add_argument("--early_stopping_min_delta", type=float, default=default_cfg.early_stopping_min_delta)

    args = parser.parse_args()

    return Config(
        data_dir=args.data_dir,
        use_charge=bool(args.use_charge),
        use_discharge=bool(args.use_discharge),
        window_size=args.window_size,
        train_vehicle_count=args.train_vehicle_count,
        val_vehicle_count=args.val_vehicle_count,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        branch_hidden_dim=args.branch_hidden_dim,
        fusion_dim=args.fusion_dim,
        tcn_levels=args.tcn_levels,
        tcn_kernel_size=args.tcn_kernel_size,
        kan_hidden_dim=args.kan_hidden_dim,
        kan_grid_size=args.kan_grid_size,
        point_loss=args.point_loss,
        huber_delta=args.huber_delta,
        point_loss_weight=args.point_loss_weight,
        slope_loss_weight=args.slope_loss_weight,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
        save_dir=args.save_dir,
        plot_dpi=args.plot_dpi,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
    )


def get_enabled_branches(cfg: Config) -> List[str]:
    enabled = []
    if cfg.use_charge:
        enabled.append("charge")
    if cfg.use_discharge:
        enabled.append("discharge")
    if len(enabled) == 0:
        raise ValueError("至少需要启用一个输入分支。")
    return enabled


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
    arr = pd.read_csv(csv_path).values
    return sanitize_array(arr)


def load_vehicle_data(vehicle_dir: str, enabled_branches: Sequence[str]) -> Dict[str, np.ndarray]:
    data: Dict[str, np.ndarray] = {}
    row_count = None
    for branch in enabled_branches:
        csv_path = os.path.join(vehicle_dir, BRANCH_TO_FILE[branch])
        arr = read_csv_array(csv_path)
        if row_count is None:
            row_count = arr.shape[0]
        elif arr.shape[0] != row_count:
            raise ValueError(f"{vehicle_dir} 中 {branch} 行数与其他文件不一致。")
        data[branch] = arr

    smooth_path = os.path.join(vehicle_dir, "SOH_smooth.csv")
    raw_path = os.path.join(vehicle_dir, "SOH.csv")
    smooth = read_csv_array(smooth_path)
    raw = read_csv_array(raw_path)
    if smooth.ndim == 1:
        smooth = smooth.reshape(-1, 1)
    if raw.ndim == 1:
        raw = raw.reshape(-1, 1)
    if smooth.shape[1] != 1 or raw.shape[1] != 1:
        raise ValueError(f"{vehicle_dir} 中 SOH.csv 与 SOH_smooth.csv 都必须只有 1 列。")
    if row_count is not None and (smooth.shape[0] != row_count or raw.shape[0] != row_count):
        raise ValueError(f"{vehicle_dir} 中 SOH 文件行数与特征文件不一致。")

    data["soh_smooth"] = smooth.astype(np.float32)
    data["soh_raw"] = raw.astype(np.float32)
    return data


def preload_vehicle_data(vehicle_dirs: Sequence[str], enabled_branches: Sequence[str]) -> Dict[str, Dict[str, np.ndarray]]:
    cache = {}
    for vehicle_dir in vehicle_dirs:
        cache[vehicle_dir] = load_vehicle_data(vehicle_dir, enabled_branches)
    return cache


def fit_feature_scalers_from_cache(
    vehicle_dirs: Sequence[str],
    enabled_branches: Sequence[str],
    raw_cache: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, Dict[str, StandardScaler]]:
    vehicle_feature_scalers: Dict[str, Dict[str, StandardScaler]] = {}
    for vehicle_dir in vehicle_dirs:
        vehicle_data = raw_cache[vehicle_dir]
        branch_scalers: Dict[str, StandardScaler] = {}
        for branch in enabled_branches:
            x = np.asarray(vehicle_data[branch], dtype=np.float32)
            branch_scalers[branch] = StandardScaler().fit(x)
        vehicle_feature_scalers[vehicle_dir] = branch_scalers
    return vehicle_feature_scalers


def trim_target_by_window(target: np.ndarray, window_size: int) -> np.ndarray:
    target = np.asarray(target, dtype=np.float32)
    if target.ndim == 1:
        target = target.reshape(-1, 1)
    if target.shape[0] < window_size:
        return target[:0].reshape(0, target.shape[1])
    return target[window_size - 1 :].astype(np.float32)


def fit_label_scalers_from_cache(
    vehicle_dirs: Sequence[str],
    raw_cache: Dict[str, Dict[str, np.ndarray]],
    window_size: int,
) -> Dict[str, MinMaxScaler]:
    label_scalers: Dict[str, MinMaxScaler] = {}
    for vehicle_dir in vehicle_dirs:
        smooth_y = trim_target_by_window(raw_cache[vehicle_dir]["soh_smooth"], window_size).reshape(-1)
        if smooth_y.size == 0:
            continue
        label_scalers[vehicle_dir] = MinMaxScaler().fit(smooth_y)
    return label_scalers


def compute_window_line_targets(
    full_smooth_orig: np.ndarray,
    label_scaler: MinMaxScaler,
    window_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    对每个长度为 window_size 的窗口，用窗口内 smooth SOH 拟合一条直线：
        y = intercept + slope * x

    返回：
    - trend_start: 拟合直线在窗口起点 x=0 处的截距
    - slope_target: 窗口平均斜率
    """
    full_smooth_orig = np.asarray(full_smooth_orig, dtype=np.float32).reshape(-1)
    full_smooth_norm = label_scaler.transform(full_smooth_orig)

    num_windows = max(0, full_smooth_orig.shape[0] - window_size + 1)
    trend_starts = np.zeros(num_windows, dtype=np.float32)
    slope_targets = np.zeros(num_windows, dtype=np.float32)
    x_all = np.arange(window_size, dtype=np.float32)

    for start in range(num_windows):
        y_norm = full_smooth_norm[start:start + window_size]
        x_mean = float(np.mean(x_all))
        y_mean = float(np.mean(y_norm))
        denom = float(np.sum((x_all - x_mean) ** 2))
        slope = float(np.sum((x_all - x_mean) * (y_norm - y_mean)) / max(denom, 1e-8))
        intercept = float(y_mean - slope * x_mean)

        trend_starts[start] = intercept
        slope_targets[start] = slope

    return trend_starts, slope_targets


def build_preprocessed_vehicle_cache(
    vehicle_dirs: Sequence[str],
    enabled_branches: Sequence[str],
    feature_scalers: Dict[str, Dict[str, StandardScaler]],
    label_scalers: Dict[str, MinMaxScaler],
    window_size: int,
    raw_cache: Dict[str, Dict[str, np.ndarray]],
):
    processed_cache = {}
    for vehicle_dir in vehicle_dirs:
        vehicle_data = raw_cache[vehicle_dir]
        smooth_y_orig = trim_target_by_window(vehicle_data["soh_smooth"], window_size).astype(np.float32, copy=False).reshape(-1)
        raw_y_orig = trim_target_by_window(vehicle_data["soh_raw"], window_size).astype(np.float32, copy=False).reshape(-1)
        if smooth_y_orig.shape[0] <= 0:
            print(f"[Warning] {os.path.basename(vehicle_dir)} 样本数不足 window_size={window_size}，已跳过。")
            continue

        label_scaler = label_scalers.get(vehicle_dir, None)
        if label_scaler is None:
            print(f"[Warning] {os.path.basename(vehicle_dir)} trim 后标签为空，已跳过。")
            continue

        full_smooth_orig = np.asarray(vehicle_data["soh_smooth"], dtype=np.float32).reshape(-1)
        trend_starts_all, slope_targets_all = compute_window_line_targets(
            full_smooth_orig=full_smooth_orig,
            label_scaler=label_scaler,
            window_size=window_size,
        )
        smooth_y_norm = label_scaler.transform(smooth_y_orig)

        branch_sequences = {}
        for branch in enabled_branches:
            x = feature_scalers[vehicle_dir][branch].transform(vehicle_data[branch]).astype(np.float32, copy=False)
            branch_sequences[branch] = np.ascontiguousarray(x, dtype=np.float32)

        processed_cache[vehicle_dir] = {
            "vehicle_name": os.path.basename(vehicle_dir),
            "branch_sequences": branch_sequences,
            "smooth_y": np.ascontiguousarray(smooth_y_norm, dtype=np.float32),
            "smooth_y_orig": np.ascontiguousarray(smooth_y_orig, dtype=np.float32),
            "raw_y": np.ascontiguousarray(raw_y_orig, dtype=np.float32),
            "trend_start": np.ascontiguousarray(trend_starts_all.astype(np.float32), dtype=np.float32),
            "slope_target": np.ascontiguousarray(slope_targets_all.astype(np.float32), dtype=np.float32),
            "label_min": float(label_scaler.min[0]),
            "label_max": float(label_scaler.max[0]),
            "num_samples": int(smooth_y_orig.size),
        }
    return processed_cache


class SOHDataset(Dataset):
    def __init__(self, vehicle_items: Sequence[Dict], window_size: int):
        self.window_size = int(window_size)
        self.vehicle_items = []
        self.lengths = []
        for item in vehicle_items:
            num_samples = int(item["num_samples"])
            if num_samples <= 0:
                continue
            branch_tensors = {k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in item["branch_sequences"].items()}
            smooth_y = torch.from_numpy(np.asarray(item["smooth_y"], dtype=np.float32))
            smooth_y_orig = torch.from_numpy(np.asarray(item["smooth_y_orig"], dtype=np.float32))
            raw_y = torch.from_numpy(np.asarray(item["raw_y"], dtype=np.float32))
            trend_start = torch.from_numpy(np.asarray(item["trend_start"], dtype=np.float32))
            slope_target = torch.from_numpy(np.asarray(item["slope_target"], dtype=np.float32))
            self.vehicle_items.append(
                {
                    "vehicle_name": item["vehicle_name"],
                    "branch_tensors": branch_tensors,
                    "smooth_y": smooth_y,
                    "smooth_y_orig": smooth_y_orig,
                    "raw_y": raw_y,
                    "trend_start": trend_start,
                    "slope_target": slope_target,
                    "label_min": float(item["label_min"]),
                    "label_max": float(item["label_max"]),
                    "num_samples": num_samples,
                }
            )
            self.lengths.append(num_samples)

        self.enabled_branches = list(self.vehicle_items[0]["branch_tensors"].keys()) if self.vehicle_items else []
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
        vehicle_item = self.vehicle_items[vehicle_pos]
        end_idx = local_idx + self.window_size

        sample = {
            "y": vehicle_item["smooth_y"][local_idx].view(1),
            "orig_y": vehicle_item["smooth_y_orig"][local_idx].view(1),
            "raw_y": vehicle_item["raw_y"][local_idx].view(1),
            "trend_start": vehicle_item["trend_start"][local_idx].view(1),
            "slope_target": vehicle_item["slope_target"][local_idx].view(1),
            "label_min": torch.tensor([vehicle_item["label_min"]], dtype=torch.float32),
            "label_max": torch.tensor([vehicle_item["label_max"]], dtype=torch.float32),
            "sample_index": torch.tensor([local_idx + self.window_size], dtype=torch.int64),
        }
        for branch in self.enabled_branches:
            sample[branch] = vehicle_item["branch_tensors"][branch][local_idx:end_idx]
        return sample


def create_dataloader(
    vehicle_items: Sequence[Dict],
    window_size: int,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
):
    dataset = SOHDataset(vehicle_items=vehicle_items, window_size=window_size)
    loader_kwargs = dict(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(**loader_kwargs)
    return dataset, loader


def collect_vehicle_items(vehicle_dirs: Sequence[str], processed_cache: Dict[str, Dict]) -> List[Dict]:
    items = []
    for vehicle_dir in vehicle_dirs:
        item = processed_cache.get(vehicle_dir, None)
        if item is None:
            continue
        if item["num_samples"] <= 0:
            print(f"[Warning] {item['vehicle_name']} 无有效样本，已跳过。")
            continue
        items.append(item)
    return items


def build_random_train_loader(
    train_vehicle_dirs: Sequence[str],
    processed_cache: Dict[str, Dict],
    window_size: int,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
):
    vehicle_items = collect_vehicle_items(train_vehicle_dirs, processed_cache)
    dataset, loader = create_dataloader(vehicle_items, window_size, batch_size, True, num_workers, pin_memory)
    num_samples = len(dataset)
    if num_samples == 0:
        raise ValueError("训练集中没有可用样本。")
    return {"loader": loader, "num_samples": num_samples}


def build_global_eval_loader(
    vehicle_dirs: Sequence[str],
    processed_cache: Dict[str, Dict],
    window_size: int,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
):
    vehicle_items = collect_vehicle_items(vehicle_dirs, processed_cache)
    dataset, loader = create_dataloader(vehicle_items, window_size, batch_size, False, num_workers, pin_memory)
    num_samples = len(dataset)
    if num_samples == 0:
        raise ValueError("评估集中没有可用样本。")
    return {"loader": loader, "num_samples": num_samples}


def build_vehicle_loader_cache(
    vehicle_dirs: Sequence[str],
    processed_cache: Dict[str, Dict],
    window_size: int,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
):
    loader_cache = {}
    total_samples = 0
    for vehicle_dir in vehicle_dirs:
        item = processed_cache.get(vehicle_dir, None)
        if item is None or item["num_samples"] <= 0:
            continue
        dataset, loader = create_dataloader([item], window_size, batch_size, False, num_workers, pin_memory)
        loader_cache[vehicle_dir] = {
            "vehicle_name": item["vehicle_name"],
            "loader": loader,
            "smooth_y": item["smooth_y"],
            "smooth_y_orig": item["smooth_y_orig"],
            "raw_y": item["raw_y"],
            "label_min": item["label_min"],
            "label_max": item["label_max"],
            "num_samples": len(dataset),
        }
        total_samples += len(dataset)
    return loader_cache, total_samples


def validate_and_get_input_dims(
    vehicle_dirs: Sequence[str],
    enabled_branches: Sequence[str],
    raw_cache: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, int]:
    expected_dims = None
    for vehicle_dir in vehicle_dirs:
        vehicle_data = raw_cache.get(vehicle_dir, None)
        if vehicle_data is None:
            continue
        current_dims = {branch: int(vehicle_data[branch].shape[1]) for branch in enabled_branches}
        if expected_dims is None:
            expected_dims = current_dims
            continue
        for branch in enabled_branches:
            if current_dims[branch] != expected_dims[branch]:
                raise ValueError(
                    f"特征维度不一致：{os.path.basename(vehicle_dir)} 的 {branch} 维度为 {current_dims[branch]}，期望为 {expected_dims[branch]}。"
                )
    if expected_dims is None:
        raise ValueError("没有可用车辆，无法推断 input_dims。")
    return expected_dims


def build_model(input_dims: Dict[str, int], cfg: Config) -> MultiBranchSOHModel:
    return MultiBranchSOHModel(
        charge_input_dim=input_dims.get("charge"),
        discharge_input_dim=input_dims.get("discharge"),
        use_charge=cfg.use_charge,
        use_discharge=cfg.use_discharge,
        branch_hidden_dim=cfg.branch_hidden_dim,
        fusion_dim=cfg.fusion_dim,
        tcn_levels=cfg.tcn_levels,
        tcn_kernel_size=cfg.tcn_kernel_size,
        kan_hidden_dim=cfg.kan_hidden_dim,
        kan_grid_size=cfg.kan_grid_size,
        max_window_size=max(512, cfg.window_size),
    )


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    non_blocking = device.type == "cuda"
    return {k: v.to(device, non_blocking=non_blocking) for k, v in batch.items()}


def forward_model(model: MultiBranchSOHModel, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    return model(
        charge_x=batch.get("charge", None),
        discharge_x=batch.get("discharge", None),
    )


def forward_model_with_weights(
    model: MultiBranchSOHModel,
    batch: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    inputs = model._collect_inputs(
        charge_x=batch.get("charge", None),
        discharge_x=batch.get("discharge", None),
    )
    batch_size, current_device = model._infer_batch_size_device(inputs)
    tokens, _ = model._encode_tokens(inputs)
    if not tokens:
        raise ValueError("当前前向中没有任何真实可用分支。")
    availability_mask = model._build_availability_mask(tokens, batch_size, current_device)
    fused_repr, gate_weights = model.fusion(tokens=tokens, availability_mask=availability_mask)
    pred = model.regressor(fused_repr)
    return pred, gate_weights


def format_branch_weights(branch_weights: Dict[str, float], enabled_branches: Sequence[str]) -> str:
    parts = []
    for branch in enabled_branches:
        if branch in branch_weights:
            parts.append(f"{branch}={branch_weights[branch]:.4f}")
    return ", ".join(parts)


def align_prediction_and_target(pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if pred.shape == target.shape:
        return pred, target
    if pred.numel() == target.numel():
        return pred.reshape_as(target), target
    raise ValueError(f"模型输出与标签 shape 不匹配：pred={tuple(pred.shape)}, target={tuple(target.shape)}")


def build_point_criterion(cfg: Config):
    if cfg.point_loss == "mse":
        return nn.MSELoss()
    return nn.HuberLoss(delta=cfg.huber_delta)


def compute_window_slope_constraint_loss(
    pred: torch.Tensor,
    trend_start: torch.Tensor,
    slope_target: torch.Tensor,
    window_size: int,
) -> torch.Tensor:
    """
    用单点预测值构造“隐含窗口斜率”，并与窗口内真实 smooth SOH 拟合得到的 slope_target 对齐：

        pred_slope = (pred - trend_start) / (window_size - 1)
    """
    denom = max(int(window_size) - 1, 1)
    pred_slope = (pred.reshape_as(trend_start) - trend_start) / float(denom)
    return F.mse_loss(pred_slope, slope_target)


def train_one_epoch_random_batch(
    model: MultiBranchSOHModel,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    point_criterion: nn.Module,
    device: torch.device,
    cfg: Config,
) -> Dict[str, float]:
    model.train()
    total_samples = 0
    total_loss = 0.0
    point_sum = 0.0
    slope_sum = 0.0
    fusion_weight_sums = {branch: 0.0 for branch in train_loader.dataset.enabled_branches}

    for batch in train_loader:
        batch = move_batch_to_device(batch, device)
        target = batch["y"]

        optimizer.zero_grad(set_to_none=True)
        pred, gate_weights = forward_model_with_weights(model=model, batch=batch)
        pred, target = align_prediction_and_target(pred, target)

        point_loss = point_criterion(pred, target)
        slope_loss = compute_window_slope_constraint_loss(
            pred=pred,
            trend_start=batch["trend_start"],
            slope_target=batch["slope_target"],
            window_size=cfg.window_size,
        )
        loss = cfg.point_loss_weight * point_loss + cfg.slope_loss_weight * slope_loss
        loss.backward()

        if cfg.grad_clip is not None and cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        cur_batch_size = target.size(0)
        total_samples += cur_batch_size
        total_loss += loss.item() * cur_batch_size
        point_sum += point_loss.item() * cur_batch_size
        slope_sum += slope_loss.item() * cur_batch_size
        for branch, weights in gate_weights.items():
            fusion_weight_sums[branch] += weights.detach().sum().item()

    total_samples = max(total_samples, 1)
    avg_fusion_weights = {
        branch: fusion_weight_sums[branch] / total_samples
        for branch in fusion_weight_sums
    }
    return {
        "loss": total_loss / total_samples,
        "point_loss": point_sum / total_samples,
        "slope_loss": slope_sum / total_samples,
        "total_samples": total_samples,
        "avg_fusion_weights": avg_fusion_weights,
    }


@torch.no_grad()
def evaluate_loader(
    model: MultiBranchSOHModel,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    preds = []
    targets = []

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        target_orig = batch["orig_y"]
        pred = forward_model(model, batch)
        pred, _ = align_prediction_and_target(pred, batch["y"])

        label_min = batch["label_min"]
        label_max = batch["label_max"]
        denom = torch.clamp(label_max - label_min, min=1e-8)
        pred_denorm = pred * denom + label_min

        preds.append(pred_denorm.detach().cpu().reshape(-1).numpy())
        targets.append(target_orig.detach().cpu().reshape(-1).numpy())

    if not preds:
        raise ValueError("评估 loader 中没有可用样本。")
    preds = np.concatenate(preds, axis=0).astype(np.float32)
    targets = np.concatenate(targets, axis=0).astype(np.float32)
    mae = float(np.mean(np.abs(preds - targets)))
    rmse = float(np.sqrt(np.mean((preds - targets) ** 2)))
    return mae, rmse


@torch.no_grad()
def predict_single_vehicle_from_loader(
    model: MultiBranchSOHModel,
    loader: DataLoader,
    raw_y: np.ndarray,
    smooth_y: np.ndarray,
    device: torch.device,
):
    model.eval()
    pred_list = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        pred = forward_model(model, batch)

        label_min = batch["label_min"]
        label_max = batch["label_max"]
        denom = torch.clamp(label_max - label_min, min=1e-8)
        pred_denorm = pred * denom + label_min
        pred_list.append(pred_denorm.detach().cpu().reshape(-1).numpy())

    pred_soh = np.concatenate(pred_list, axis=0).astype(np.float32) if pred_list else np.empty((0,), dtype=np.float32)
    raw_y = np.asarray(raw_y, dtype=np.float32).reshape(-1)
    smooth_y = np.asarray(smooth_y, dtype=np.float32).reshape(-1)
    sample_indices = np.arange(1, smooth_y.shape[0] + 1, dtype=np.int64)
    return pred_soh, raw_y, smooth_y, sample_indices


@torch.no_grad()
def evaluate_vehicle_loader_cache(
    model: MultiBranchSOHModel,
    loader_cache: Dict[str, Dict],
    device: torch.device,
) -> Tuple[float, float, List[Dict]]:
    all_preds = []
    all_targets = []
    vehicle_results = []

    for _, item in loader_cache.items():
        pred_soh, raw_target, smooth_target, sample_indices = predict_single_vehicle_from_loader(
            model=model,
            loader=item["loader"],
            raw_y=item["raw_y"],
            smooth_y=item["smooth_y_orig"],
            device=device,
        )
        if smooth_target.size == 0:
            continue
        mae = float(np.mean(np.abs(pred_soh - smooth_target)))
        rmse = float(np.sqrt(np.mean((pred_soh - smooth_target) ** 2)))
        result = {
            "vehicle_name": item["vehicle_name"],
            "sample_index": sample_indices,
            "raw_soh": raw_target,
            "smooth_soh": smooth_target,
            "pred_soh": pred_soh,
            "mae": mae,
            "rmse": rmse,
        }
        vehicle_results.append(result)
        all_preds.append(pred_soh)
        all_targets.append(smooth_target)

    if not vehicle_results:
        raise ValueError("没有可评估的车辆。")

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    mae = float(np.mean(np.abs(all_preds - all_targets)))
    rmse = float(np.sqrt(np.mean((all_preds - all_targets) ** 2)))
    return mae, rmse, vehicle_results


def plot_vehicle_result(item: Dict, save_dir: str, dpi: int = 180) -> str:
    vehicle_name = item["vehicle_name"]
    x_axis = np.asarray(item["sample_index"], dtype=np.int32)
    raw_soh = np.asarray(item["raw_soh"], dtype=np.float32)
    smooth_soh = np.asarray(item["smooth_soh"], dtype=np.float32)
    pred_soh = np.asarray(item["pred_soh"], dtype=np.float32)

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{vehicle_name}.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x_axis, raw_soh, linewidth=1.2, alpha=0.65, label="Raw SOH")
    ax.plot(x_axis, smooth_soh, linewidth=1.8, label="Smooth SOH")
    ax.plot(x_axis, pred_soh, linewidth=2.0, linestyle="--", label="Pred SOH")
    ax.set_title(f"{vehicle_name} SOH Curves\nMAE={item['mae']:.4f}, RMSE={item['rmse']:.4f}")
    ax.set_xlabel("Sample Index (1-based)")
    ax.set_ylabel("SOH")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def save_results(
    cfg: Config,
    model: MultiBranchSOHModel,
    input_dims: Dict[str, int],
    feature_scalers: Dict[str, Dict[str, StandardScaler]],
    label_scalers: Dict[str, MinMaxScaler],
    vehicle_results: Sequence[Dict],
    mae: float,
    rmse: float,
    best_val_mae: float,
    best_val_rmse: float,
):
    os.makedirs(cfg.save_dir, exist_ok=True)
    prediction_dir = os.path.join(cfg.save_dir, "test_predictions_by_vehicle")
    plot_dir = os.path.join(cfg.save_dir, "test_plots_by_vehicle")
    os.makedirs(prediction_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    saved_prediction_files = []
    saved_plot_files = []
    vehicle_metrics_records = []

    for item in vehicle_results:
        vehicle_name = item["vehicle_name"]
        save_path = os.path.join(prediction_dir, f"{vehicle_name}.csv")
        data = {
            "raw_soh": item["raw_soh"],
            "smooth_soh": item["smooth_soh"],
            "pred_soh": item["pred_soh"],
            "sample_index": item["sample_index"],
        }
        pd.DataFrame(data).to_csv(save_path, index=False)
        saved_prediction_files.append(save_path)

        plot_path = plot_vehicle_result(item=item, save_dir=plot_dir, dpi=cfg.plot_dpi)
        saved_plot_files.append(plot_path)

        vehicle_metrics_records.append(
            {
                "vehicle_name": vehicle_name,
                "mae": item["mae"],
                "rmse": item["rmse"],
                "prediction_csv": save_path,
                "plot_png": plot_path,
            }
        )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": asdict(cfg),
        "input_dims": input_dims,
        "scalers": {
            "feature_scalers": {
                vehicle_dir: {branch: scaler.state_dict() for branch, scaler in branch_scalers.items()}
                for vehicle_dir, branch_scalers in feature_scalers.items()
            },
            "label_scalers": {vehicle_dir: scaler.state_dict() for vehicle_dir, scaler in label_scalers.items()},
        },
        "best_val_mae": best_val_mae,
        "best_val_rmse": best_val_rmse,
    }
    checkpoint_path = os.path.join(cfg.save_dir, "best_model.pt")
    torch.save(checkpoint, checkpoint_path)

    config_path = os.path.join(cfg.save_dir, "run_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    metrics_path = os.path.join(cfg.save_dir, "test_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_val_mae": best_val_mae,
                "best_val_rmse": best_val_rmse,
                "test_mae": mae,
                "test_rmse": rmse,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    vehicle_metrics_path = os.path.join(cfg.save_dir, "test_metrics_by_vehicle.csv")
    pd.DataFrame(vehicle_metrics_records).to_csv(vehicle_metrics_path, index=False)

    return saved_prediction_files, saved_plot_files, checkpoint_path, config_path, metrics_path, vehicle_metrics_path


def run_experiment(cfg: Config):
    set_seed(cfg.seed)
    os.makedirs(cfg.save_dir, exist_ok=True)

    enabled_branches = get_enabled_branches(cfg)
    vehicle_dirs = get_vehicle_dirs(cfg.data_dir)
    min_required = cfg.train_vehicle_count + cfg.val_vehicle_count + 1
    if len(vehicle_dirs) < min_required:
        raise ValueError(
            f"Vehicle 目录数量必须至少为 {min_required}（train={cfg.train_vehicle_count}, val={cfg.val_vehicle_count}, test>=1）。"
        )

    train_vehicle_dirs = vehicle_dirs[:cfg.train_vehicle_count]
    val_start = cfg.train_vehicle_count
    val_end = cfg.train_vehicle_count + cfg.val_vehicle_count
    val_vehicle_dirs = vehicle_dirs[val_start:val_end]
    test_start = len(vehicle_dirs) - cfg.test_vehicle_count
    test_vehicle_dirs = vehicle_dirs[test_start:]

    print("=" * 96)
    print("启用分支:", enabled_branches)
    print("训练车辆目录:", [os.path.basename(p) for p in train_vehicle_dirs])
    print("验证车辆目录:", [os.path.basename(p) for p in val_vehicle_dirs])
    print("测试车辆目录:", [os.path.basename(p) for p in test_vehicle_dirs])
    print(f"window_size: {cfg.window_size}")
    print("标签使用: SOH_smooth.csv；最终保存与作图同时包含 SOH.csv 原始标签。")
    print("特征归一化: 每辆车各自进行特征标准化。")
    print("标签归一化: 每辆车对 trim 后的 smooth SOH 直接做 0-1 归一化。")
    print(f"点值损失: {cfg.point_loss}, huber_delta={cfg.huber_delta}")
    print(f"附加损失: 窗口斜率约束损失, slope_loss_weight={cfg.slope_loss_weight}")
    print("模型: 无 Dropout，标准TCN + 自适应掩码加权融合 + KAN头。")
    print(f"num_workers={cfg.num_workers}（0 最稳定；仅在数据加载成为瓶颈时再尝试增大）")
    print("=" * 96)

    raw_cache = preload_vehicle_data(vehicle_dirs, enabled_branches)
    feature_scalers = fit_feature_scalers_from_cache(vehicle_dirs, enabled_branches, raw_cache)
    label_scalers = fit_label_scalers_from_cache(vehicle_dirs, raw_cache, cfg.window_size)
    input_dims = validate_and_get_input_dims(vehicle_dirs, enabled_branches, raw_cache)
    processed_cache = build_preprocessed_vehicle_cache(vehicle_dirs, enabled_branches, feature_scalers, label_scalers, cfg.window_size, raw_cache)
    del raw_cache

    device = torch.device(cfg.device)
    pin_memory = device.type == "cuda"

    train_bundle = build_random_train_loader(train_vehicle_dirs, processed_cache, cfg.window_size, cfg.batch_size, cfg.num_workers, pin_memory)
    val_bundle = build_global_eval_loader(val_vehicle_dirs, processed_cache, cfg.window_size, cfg.batch_size, cfg.num_workers, pin_memory)
    test_loader_cache, total_test_samples = build_vehicle_loader_cache(test_vehicle_dirs, processed_cache, cfg.window_size, cfg.batch_size, cfg.num_workers, pin_memory)
    if len(test_loader_cache) == 0:
        raise ValueError("测试集中没有可用样本。")

    model = build_model(input_dims=input_dims, cfg=cfg).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))
    point_criterion = build_point_criterion(cfg)

    best_val_mae = math.inf
    best_val_rmse = math.inf
    best_state = None
    no_improve_count = 0

    print(f"训练样本数: {train_bundle['num_samples']}")
    print(f"验证样本数: {val_bundle['num_samples']}")
    print(f"测试样本数: {total_test_samples}")
    print(f"模型运行设备: {device}")
    print("-" * 96)

    for epoch in range(1, cfg.epochs + 1):
        train_stats = train_one_epoch_random_batch(
            model=model,
            train_loader=train_bundle["loader"],
            optimizer=optimizer,
            point_criterion=point_criterion,
            device=device,
            cfg=cfg,
        )
        scheduler.step()

        val_mae, val_rmse = evaluate_loader(
            model=model,
            loader=val_bundle["loader"],
            device=device,
        )

        improved = val_mae < (best_val_mae - cfg.early_stopping_min_delta)
        if improved:
            best_val_mae = val_mae
            best_val_rmse = val_rmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve_count = 0
        else:
            no_improve_count += 1

        if epoch == 1 or epoch % 10 == 0 or epoch == cfg.epochs or improved:
            fusion_weight_str = format_branch_weights(train_stats["avg_fusion_weights"], enabled_branches)
            print(
                f"Epoch [{epoch:03d}/{cfg.epochs:03d}] "
                f"Loss={train_stats['loss']:.6f} "
                f"Point={train_stats['point_loss']:.6f} "
                f"Slope={train_stats['slope_loss']:.6f} "
                f"ValMAE={val_mae:.6f} "
                f"ValRMSE={val_rmse:.6f} "
                f"LR={optimizer.param_groups[0]['lr']:.8f} "
                f"NoImprove={no_improve_count}/{cfg.early_stopping_patience} "
                f"FusionWeights=[{fusion_weight_str}]"
            )

        if no_improve_count >= cfg.early_stopping_patience:
            print("-" * 96)
            print(f"Early stopping at epoch {epoch}. Best Val MAE={best_val_mae:.6f}, Best Val RMSE={best_val_rmse:.6f}")
            print("-" * 96)
            break

    if best_state is None:
        raise RuntimeError("训练过程中未得到可保存的最优模型。")

    model.load_state_dict(best_state)
    mae, rmse, vehicle_results = evaluate_vehicle_loader_cache(
        model=model,
        loader_cache=test_loader_cache,
        device=device,
    )

    print("-" * 96)
    print(f"Best Val MAE : {best_val_mae:.6f}")
    print(f"Best Val RMSE: {best_val_rmse:.6f}")
    print(f"Test MAE     : {mae:.6f}")
    print(f"Test RMSE    : {rmse:.6f}")
    print("-" * 96)

    saved_prediction_files, saved_plot_files, checkpoint_path, config_path, metrics_path, vehicle_metrics_path = save_results(
        cfg=cfg,
        model=model,
        input_dims=input_dims,
        feature_scalers=feature_scalers,
        label_scalers=label_scalers,
        vehicle_results=vehicle_results,
        mae=mae,
        rmse=rmse,
        best_val_mae=best_val_mae,
        best_val_rmse=best_val_rmse,
    )

    print("按 Vehicle 保存的测试预测文件:")
    for path in saved_prediction_files:
        print("  ", path)
    print("按 Vehicle 保存的测试曲线图:")
    for path in saved_plot_files:
        print("  ", path)
    print(f"按 Vehicle 保存的测试指标表: {vehicle_metrics_path}")
    print(f"模型权重已保存到: {checkpoint_path}")
    print(f"运行配置已保存到: {config_path}")
    print(f"测试指标已保存到: {metrics_path}")

    return {
        "best_val_mae": best_val_mae,
        "best_val_rmse": best_val_rmse,
        "test_mae": mae,
        "test_rmse": rmse,
        "prediction_files": saved_prediction_files,
        "plot_files": saved_plot_files,
        "vehicle_metrics_path": vehicle_metrics_path,
        "checkpoint_path": checkpoint_path,
        "config_path": config_path,
        "metrics_path": metrics_path,
    }


def main():
    cfg = parse_args()
    run_experiment(cfg)


if __name__ == "__main__":
    main()
