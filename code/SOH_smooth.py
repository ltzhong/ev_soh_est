import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def gaussian_smooth_1d(observations, window_size, sigma):
    """
    对一维序列进行高斯平滑

    参数
    ----
    observations : array-like
        输入观测序列
    window_size : int
        高斯窗口大小，必须为奇数
    sigma : float
        高斯分布的标准差，控制平滑程度

    返回
    ----
    smoothed : np.ndarray
        平滑后的序列
    """
    observations = np.asarray(observations, dtype=float)

    if len(observations) == 0:
        return observations

    # 确保窗口大小为奇数
    if window_size % 2 == 0:
        window_size += 1

    # 创建高斯窗口
    kernel = np.arange(window_size) - window_size // 2
    kernel = np.exp(-kernel**2 / (2 * sigma**2))
    kernel = kernel / kernel.sum()

    # 镜像反射填充边界
    pad_size = window_size // 2
    padded = np.pad(observations, pad_size, mode='reflect')
    
    # 使用卷积进行平滑
    convolved = np.convolve(padded, kernel, mode='valid')
    
    # 确保输出长度与输入一致
    smoothed = convolved

    return smoothed


def smooth_soh_file(soh_csv_path, window_size, sigma):
    """
    对单个 SOH.csv 文件进行平滑处理：
    1. 先剔除 SOH=0 的点
    2. 对非零 SOH 序列做高斯平滑
    3. 再将原来为 0 的位置插回去
    4. 保存为与 SOH.csv 同级的 SOH_smooth.csv

    参数
    ----
    soh_csv_path : str or Path
        SOH.csv 文件路径
    window_size : int
        高斯窗口大小
    sigma : float
        高斯分布的标准差

    返回
    ----
    smooth_csv_path : Path
        保存后的 SOH_smooth.csv 路径
    """
    soh_csv_path = Path(soh_csv_path)

    if not soh_csv_path.exists():
        raise FileNotFoundError(f"文件不存在: {soh_csv_path}")

    df = pd.read_csv(soh_csv_path)

    if "SOH" not in df.columns:
        raise ValueError(f"{soh_csv_path} 中未找到 'SOH' 列")

    soh = df["SOH"].astype(float).copy()
    nonzero_mask = soh != 0

    # 如果全是 0，直接原样保存
    if nonzero_mask.sum() == 0:
        smooth_df = pd.DataFrame({"SOH": soh.values})
        smooth_csv_path = soh_csv_path.parent / "SOH_smooth.csv"
        smooth_df.to_csv(smooth_csv_path, index=False)
        return smooth_csv_path

    # 剔除 0 值后形成连续序列
    soh_nonzero = soh[nonzero_mask].reset_index(drop=True).values

    # 高斯平滑
    soh_nonzero_smooth = gaussian_smooth_1d(
        soh_nonzero,
        window_size=window_size,
        sigma=sigma
    )

    # 将平滑后的非零结果插回原始位置
    soh_smooth_full = soh.copy()
    soh_smooth_full.loc[nonzero_mask] = soh_nonzero_smooth
    soh_smooth_full.loc[~nonzero_mask] = 0.0

    smooth_df = pd.DataFrame({"SOH": soh_smooth_full.values})
    smooth_csv_path = soh_csv_path.parent / "SOH_smooth.csv"
    smooth_df.to_csv(smooth_csv_path, index=False)

    return smooth_csv_path


def plot_soh_curve(original_csv_path, smooth_csv_path, save_dir):
    """
    绘制单个车辆 SOH 平滑前后曲线：
    - 读取 SOH.csv 和 SOH_smooth.csv
    - 绘图时剔除值为 0 的点
    - 图像保存到 save_dir

    参数
    ----
    original_csv_path : str or Path
        原始 SOH.csv 路径
    smooth_csv_path : str or Path
        平滑后的 SOH_smooth.csv 路径
    save_dir : str or Path
        图片保存目录
    """
    original_csv_path = Path(original_csv_path)
    smooth_csv_path = Path(smooth_csv_path)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(original_csv_path)
    df_smooth = pd.read_csv(smooth_csv_path)

    if "SOH" not in df_raw.columns:
        raise ValueError(f"{original_csv_path} 中未找到 'SOH' 列")
    if "SOH" not in df_smooth.columns:
        raise ValueError(f"{smooth_csv_path} 中未找到 'SOH' 列")

    raw_soh = df_raw["SOH"].astype(float).values
    smooth_soh = df_smooth["SOH"].astype(float).values

    if len(raw_soh) != len(smooth_soh):
        raise ValueError(
            f"原始序列与平滑序列长度不一致: "
            f"{original_csv_path.name} ({len(raw_soh)}) vs {smooth_csv_path.name} ({len(smooth_soh)})"
        )

    x = np.arange(len(raw_soh))

    # 绘图时剔除 0 值点
    raw_mask = raw_soh != 0
    smooth_mask = smooth_soh != 0

    plt.figure(figsize=(10, 6))
    plt.plot(x[raw_mask], raw_soh[raw_mask], label="Original SOH", linewidth=1.5)
    plt.plot(x[smooth_mask], smooth_soh[smooth_mask], label="Gaussian Smoothed SOH", linewidth=2.0)

    vehicle_name = original_csv_path.parent.name
    plt.title(f"{vehicle_name} SOH Curve")
    plt.xlabel("Index")
    plt.ylabel("SOH")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    save_path = save_dir / f"{vehicle_name}_SOH.png"
    plt.savefig(save_path, dpi=300)
    plt.close()


def main():
    """
    主函数中控制：
    1. 数据目录
    2. 绘图保存目录
    3. gauss参数
    """
    data_root = Path("../data2_features")
    plot_save_dir = Path("../data2_SOH")

    # 高斯平滑参数，可按需要调整
    window_size = 31
    sigma = 5.0

    if not data_root.exists():
        raise FileNotFoundError(f"数据目录不存在: {data_root}")

    # 找到所有 Vehicle * 目录，并按数字排序
    vehicle_dirs = [
        d for d in data_root.iterdir()
        if d.is_dir() and re.match(r"Vehicle\s+\d+$", d.name)
    ]

    def extract_vehicle_num(path_obj):
        match = re.search(r"Vehicle\s+(\d+)$", path_obj.name)
        return int(match.group(1)) if match else float("inf")

    vehicle_dirs = sorted(vehicle_dirs, key=extract_vehicle_num)

    if len(vehicle_dirs) == 0:
        print(f"在 {data_root} 下未找到任何 'Vehicle *' 目录")
        return

    for vehicle_dir in vehicle_dirs:
        soh_csv_path = vehicle_dir / "SOH.csv"

        if not soh_csv_path.exists():
            print(f"[跳过] 未找到文件: {soh_csv_path}")
            continue

        try:
            # 1. 平滑并保存
            smooth_csv_path = smooth_soh_file(
                soh_csv_path,
                window_size=window_size,
                sigma=sigma
            )

            # 2. 绘图
            plot_soh_curve(
                original_csv_path=soh_csv_path,
                smooth_csv_path=smooth_csv_path,
                save_dir=plot_save_dir
            )

            print(f"[完成] {vehicle_dir.name}")

        except Exception as e:
            print(f"[失败] {vehicle_dir.name}: {e}")


if __name__ == "__main__":
    main()