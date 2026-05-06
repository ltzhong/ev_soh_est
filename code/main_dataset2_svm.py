import argparse
import json
import os
import random
import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import joblib
    from sklearn.svm import SVR
except ImportError as exc:
    raise ImportError("请先安装 scikit-learn 和 joblib：pip install scikit-learn joblib") from exc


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
    seed: int = 42
    save_dir: str = "outputs_data2_svm"
    plot_dpi: int = 180

    kernel: str = "rbf"
    C: float = 10.0
    epsilon: float = 0.01
    gamma: str = "scale"
    grid_search: int = 0
    train_sample_ratio: float = 0.3
    max_train_samples: int = 6000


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

    def inverse_transform(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float32)
        return (y * self.denom[0] + self.min[0]).astype(np.float32)

    def state_dict(self):
        return {"min": self.min, "max": self.max}


def parse_args() -> Config:
    default = Config()
    parser = argparse.ArgumentParser(description="Dataset2 SVM/SVR SOH 预测：32窗口充电特征 -> 窗口最后样本 smooth SOH")
    parser.add_argument("--data_dir", type=str, default=default.data_dir)
    parser.add_argument("--window_size", type=int, default=default.window_size)
    parser.add_argument("--train_vehicle_count", type=int, default=default.train_vehicle_count)
    parser.add_argument("--val_vehicle_count", type=int, default=default.val_vehicle_count)
    parser.add_argument("--test_vehicle_count", type=int, default=default.test_vehicle_count)
    parser.add_argument("--seed", type=int, default=default.seed)
    parser.add_argument("--save_dir", type=str, default=default.save_dir)
    parser.add_argument("--plot_dpi", type=int, default=default.plot_dpi)
    parser.add_argument("--kernel", type=str, default=default.kernel)
    parser.add_argument("--C", type=float, default=default.C)
    parser.add_argument("--epsilon", type=float, default=default.epsilon)
    parser.add_argument("--gamma", type=str, default=default.gamma)
    parser.add_argument("--grid_search", type=int, choices=[0, 1], default=default.grid_search)
    parser.add_argument("--train_sample_ratio", type=float, default=default.train_sample_ratio)
    parser.add_argument("--max_train_samples", type=int, default=default.max_train_samples)
    return Config(**vars(parser.parse_args()))


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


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


def make_window_matrix(x: np.ndarray, window_size: int) -> np.ndarray:
    num_windows = x.shape[0] - window_size + 1
    if num_windows <= 0:
        return np.empty((0, window_size * x.shape[1]), dtype=np.float32)
    windows = np.stack([x[i:i + window_size] for i in range(num_windows)], axis=0)
    return windows.reshape(num_windows, window_size * x.shape[1]).astype(np.float32)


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
        x_windows = make_window_matrix(x_scaled, cfg.window_size)
        y_norm = label_scaler.transform(smooth_y)

        feature_scalers[vehicle_dir] = feature_scaler
        label_scalers[vehicle_dir] = label_scaler
        processed[vehicle_dir] = {
            "vehicle_name": os.path.basename(vehicle_dir),
            "x": x_windows,
            "y": y_norm,
            "smooth_y_orig": smooth_y,
            "raw_y": raw_y,
            "sample_index": np.arange(cfg.window_size, cfg.window_size + smooth_y.size, dtype=np.int64),
            "label_min": float(label_scaler.min[0]),
            "label_max": float(label_scaler.max[0]),
        }

    return processed, feature_scalers, label_scalers


def collect_xy(vehicle_dirs: Sequence[str], processed: Dict[str, Dict]) -> Tuple[np.ndarray, np.ndarray]:
    xs = []
    ys = []
    for vehicle_dir in vehicle_dirs:
        item = processed.get(vehicle_dir)
        if item is None:
            continue
        xs.append(item["x"])
        ys.append(item["y"])
    if not xs:
        raise ValueError("没有可用样本。")
    return np.concatenate(xs, axis=0).astype(np.float32), np.concatenate(ys, axis=0).astype(np.float32)


def subsample_training_data(x: np.ndarray, y: np.ndarray, cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    total = int(x.shape[0])
    if total <= 0:
        raise ValueError("训练样本为空，无法下采样。")

    ratio = float(cfg.train_sample_ratio)
    if ratio <= 0:
        raise ValueError("--train_sample_ratio 必须大于 0。")
    ratio_count = total if ratio >= 1.0 else max(1, int(round(total * ratio)))

    max_count = int(cfg.max_train_samples)
    if max_count <= 0:
        target_count = ratio_count
    else:
        target_count = min(ratio_count, max_count)
    target_count = min(target_count, total)

    if target_count >= total:
        return x, y

    rng = np.random.default_rng(cfg.seed)
    indices = rng.choice(total, size=target_count, replace=False)
    indices.sort()
    return x[indices], y[indices]


def denorm_prediction(pred_norm: np.ndarray, item: Dict) -> np.ndarray:
    denom = max(item["label_max"] - item["label_min"], 1e-8)
    return (np.asarray(pred_norm, dtype=np.float32) * denom + item["label_min"]).astype(np.float32)


def evaluate_split(model: SVR, vehicle_dirs: Sequence[str], processed: Dict[str, Dict]) -> Tuple[float, float, List[Dict]]:
    all_preds = []
    all_targets = []
    vehicle_results = []

    for vehicle_dir in vehicle_dirs:
        item = processed.get(vehicle_dir)
        if item is None:
            continue
        pred_norm = model.predict(item["x"])
        pred_soh = denorm_prediction(pred_norm, item)
        smooth_soh = np.asarray(item["smooth_y_orig"], dtype=np.float32)
        raw_soh = np.asarray(item["raw_y"], dtype=np.float32)
        mae = float(np.mean(np.abs(pred_soh - smooth_soh)))
        rmse = float(np.sqrt(np.mean((pred_soh - smooth_soh) ** 2)))
        vehicle_results.append(
            {
                "vehicle_name": item["vehicle_name"],
                "sample_index": item["sample_index"],
                "raw_soh": raw_soh,
                "smooth_soh": smooth_soh,
                "pred_soh": pred_soh,
                "mae": mae,
                "rmse": rmse,
            }
        )
        all_preds.append(pred_soh)
        all_targets.append(smooth_soh)

    if not vehicle_results:
        raise ValueError("评估集中没有可用车辆。")
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    return float(np.mean(np.abs(all_preds - all_targets))), float(np.sqrt(np.mean((all_preds - all_targets) ** 2))), vehicle_results


def train_svr_with_optional_grid(cfg: Config, train_x: np.ndarray, train_y: np.ndarray, val_dirs: Sequence[str], processed: Dict[str, Dict]):
    candidates = [{"C": cfg.C, "epsilon": cfg.epsilon, "gamma": cfg.gamma, "kernel": cfg.kernel}]
    if cfg.grid_search:
        candidates = [
            {"C": c, "epsilon": e, "gamma": g, "kernel": cfg.kernel}
            for c in [1.0, 10.0, 100.0]
            for e in [0.005, 0.01, 0.02]
            for g in ["scale", "auto"]
        ]

    best_model = None
    best_params = None
    best_val_mae = float("inf")
    best_val_rmse = float("inf")

    for params in candidates:
        model = SVR(**params)
        model.fit(train_x, train_y)
        val_mae, val_rmse, _ = evaluate_split(model, val_dirs, processed)
        print(f"SVR params={params} ValMAE={val_mae:.6f} ValRMSE={val_rmse:.6f}")
        if val_mae < best_val_mae:
            best_model = model
            best_params = params
            best_val_mae = val_mae
            best_val_rmse = val_rmse

    return best_model, best_params, best_val_mae, best_val_rmse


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


def save_results(cfg: Config, model: SVR, best_params: Dict, vehicle_results: Sequence[Dict], val_mae: float, val_rmse: float, test_mae: float, test_rmse: float):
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

    model_path = os.path.join(cfg.save_dir, "best_model.joblib")
    joblib.dump(model, model_path)
    config_path = os.path.join(cfg.save_dir, "run_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)
    metrics_path = os.path.join(cfg.save_dir, "test_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_params": best_params,
                "val_mae": val_mae,
                "val_rmse": val_rmse,
                "test_mae": test_mae,
                "test_rmse": test_rmse,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    vehicle_metrics_path = os.path.join(cfg.save_dir, "test_metrics_by_vehicle.csv")
    pd.DataFrame(records).to_csv(vehicle_metrics_path, index=False)
    return prediction_files, plot_files, model_path, config_path, metrics_path, vehicle_metrics_path


def run_experiment(cfg: Config):
    set_seed(cfg.seed)
    vehicle_dirs = get_vehicle_dirs(cfg.data_dir)
    min_required = cfg.train_vehicle_count + cfg.val_vehicle_count + cfg.test_vehicle_count
    if len(vehicle_dirs) < min_required:
        raise ValueError(f"Vehicle 目录数量至少需要 {min_required}，当前只有 {len(vehicle_dirs)}。")

    train_dirs = vehicle_dirs[:cfg.train_vehicle_count]
    val_dirs = vehicle_dirs[cfg.train_vehicle_count:cfg.train_vehicle_count + cfg.val_vehicle_count]
    test_dirs = vehicle_dirs[-cfg.test_vehicle_count:]

    print("=" * 96)
    print("模型: SVM/SVR")
    print("输入: data2_features/Vehicle */charge_features.csv 的 32窗口展平特征")
    print("标签: 32窗口最后一个样本的 SOH_smooth.csv")
    print("训练车辆:", [os.path.basename(p) for p in train_dirs])
    print("验证车辆:", [os.path.basename(p) for p in val_dirs])
    print("测试车辆:", [os.path.basename(p) for p in test_dirs])
    print("=" * 96)

    processed, _, _ = build_processed_cache(vehicle_dirs, cfg)
    train_x, train_y = collect_xy(train_dirs, processed)
    full_train_count = int(train_x.shape[0])
    train_x, train_y = subsample_training_data(train_x, train_y, cfg)
    print(f"训练样本数: {full_train_count} -> {train_x.shape[0]}（随机下采样后）, 输入维度: {train_x.shape[1]}")
    print(f"下采样参数: train_sample_ratio={cfg.train_sample_ratio}, max_train_samples={cfg.max_train_samples}")

    model, best_params, val_mae, val_rmse = train_svr_with_optional_grid(cfg, train_x, train_y, val_dirs, processed)
    test_mae, test_rmse, vehicle_results = evaluate_split(model, test_dirs, processed)

    print("-" * 96)
    print(f"Best SVR params: {best_params}")
    print(f"Val MAE : {val_mae:.6f}")
    print(f"Val RMSE: {val_rmse:.6f}")
    print(f"Test MAE: {test_mae:.6f}")
    print(f"Test RMSE: {test_rmse:.6f}")
    print("-" * 96)

    saved = save_results(cfg, model, best_params, vehicle_results, val_mae, val_rmse, test_mae, test_rmse)
    print("按 Vehicle 保存的测试预测文件:")
    for path in saved[0]:
        print("  ", path)
    print("按 Vehicle 保存的测试曲线图:")
    for path in saved[1]:
        print("  ", path)
    print(f"模型已保存到: {saved[2]}")
    print(f"运行配置已保存到: {saved[3]}")
    print(f"测试指标已保存到: {saved[4]}")
    print(f"按 Vehicle 保存的测试指标表: {saved[5]}")


def main():
    run_experiment(parse_args())


if __name__ == "__main__":
    main()
