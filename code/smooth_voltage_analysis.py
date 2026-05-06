import os
import re
import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ================== 工具函数 ==================

def numeric_key(name: str):
    """提取数字用于排序"""
    nums = re.findall(r"\d+", str(name))
    return tuple(int(x) for x in nums) if nums else (math.inf, str(name))


def moving_average_smooth(x, window=13):
    """
    使用滑动平均平滑序列
    参数:
        x: 输入序列
        window: 滑动平均窗口长度，建议使用奇数，默认 13

    说明:
        - 使用 edge padding 处理首尾边界，避免首末值异常
        - 返回长度与原序列一致的平滑结果
    """
    x = np.asarray(x, dtype=float)
    n = len(x)

    if n == 0:
        return x.copy()

    # 若窗口大于序列长度，则动态调整为不超过序列长度的最大奇数
    if window > n:
        window = n if n % 2 == 1 else n - 1

    # 防御性处理
    if window < 1:
        return x.copy()
    if window == 1:
        return x.copy()

    # 若传入偶数窗口，则自动转为最近的较小奇数
    if window % 2 == 0:
        window -= 1
        if window < 1:
            return x.copy()

    pad = window // 2
    x_pad = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=float) / window
    smoothed = np.convolve(x_pad, kernel, mode="valid")
    return smoothed


def process_voltage_smoothing(input_root, output_root, smooth_func=moving_average_smooth, window=13):
    """
    遍历 input_root 下所有 Vehicle */charge_data/*.csv，
    对每个文件中的 voltage 列进行平滑处理，
    将结果保存到 output_root/Vehicle */smoothed_voltage/ 下，
    同时为每辆车绘制平滑后的电压曲线图。
    """
    input_root = Path(input_root)
    output_root = Path(output_root)

    # 创建输出根目录
    output_root.mkdir(parents=True, exist_ok=True)

    # 查找所有 Vehicle 目录
    vehicle_dirs = sorted(
        [p for p in input_root.iterdir() if p.is_dir() and p.name.startswith("Vehicle ")],
        key=lambda p: numeric_key(p.name)
    )

    if not vehicle_dirs:
        print(f"在 {input_root} 下未找到 Vehicle 目录。")
        return

    for v_dir in vehicle_dirs:
        print(f"正在处理: {v_dir.name}")
        charge_dir = v_dir / "charge_data"
        if not charge_dir.exists():
            print(f"  跳过: {v_dir.name} 未找到 charge_data 目录")
            continue

        # 为每辆车创建输出子目录
        v_out_dir = output_root / v_dir.name / "smoothed_voltage"
        v_out_dir.mkdir(parents=True, exist_ok=True)

        # 获取所有 CSV 充电文件
        csv_files = sorted(
            [p for p in charge_dir.iterdir() if p.is_file() and p.suffix.lower() == ".csv"],
            key=lambda p: numeric_key(p.stem)
        )

        v_curves = []  # 用于绘图，保存 (循环编号, 平滑电压序列)

        for csv_path in csv_files:
            try:
                df = pd.read_csv(csv_path)

                if "voltage" not in df.columns:
                    print(f"  跳过 {csv_path.name}: 不含 voltage 列")
                    continue

                # 读取 voltage 并转数值
                v_raw = pd.to_numeric(df["voltage"], errors="coerce").dropna().to_numpy()

                if len(v_raw) < 3:
                    print(f"  跳过 {csv_path.name}: 有效 voltage 数据过少")
                    continue

                # 平滑处理（使用滑动平均，window=13）
                v_smooth = smooth_func(v_raw, window=window)

                # 保存平滑后的电压数据
                out_csv_name = f"{csv_path.stem}_v_smooth.csv"
                out_csv_path = v_out_dir / out_csv_name
                pd.DataFrame({
                    "voltage_smooth": v_smooth
                }).to_csv(out_csv_path, index=False, encoding="utf-8-sig")

                v_curves.append((csv_path.stem, v_smooth))

            except Exception as e:
                print(f"  处理文件 {csv_path.name} 出错: {e}")

        # 绘图逻辑: 每辆车画一张图，每隔 10 个样本画一条线，使用色条代替图例
        if v_curves:
            plt.figure(figsize=(12, 6))

            cmap = plt.get_cmap("viridis")
            num_curves = len(v_curves)

            # 每 10 个循环取一个绘图
            indices = list(range(0, num_curves, 10))
            if len(indices) == 0 and num_curves > 0:
                indices = [0]

            for i in indices:
                cycle_id, v_data = v_curves[i]
                color = cmap(i / max(num_curves - 1, 1))
                plt.plot(v_data, color=color, alpha=0.6, linewidth=1)

            plt.title(f"Moving Average Filter (window=13) - {v_dir.name} (Step 10)")
            plt.xlabel("Sample Point Index")
            plt.ylabel("Voltage (V)")
            plt.grid(True, linestyle="--", alpha=0.3)

            # 添加色条
            sm = plt.cm.ScalarMappable(
                cmap=cmap,
                norm=plt.Normalize(vmin=0, vmax=max(num_curves - 1, 1))
            )
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=plt.gca())
            cbar.set_label("Cycle Progress (Index)")

            plt.tight_layout()
            plot_path = output_root / v_dir.name / f"{v_dir.name}_voltage_curves_ma.png"
            plt.savefig(plot_path, dpi=150)
            plt.close()

            print(f"  已保存绘图: {plot_path.name}")
            print(f"  已保存平滑电压数据至: {v_out_dir}")


if __name__ == "__main__":
    # 使用脚本所在目录定位，确保路径在不同环境中通用
    script_dir = Path(__file__).parent.absolute()

    # 路径配置
    INPUT_PATH = script_dir / "../../dataset/dataset2"
    OUTPUT_PATH = script_dir / "../voltage_analysis_results_ma2"

    # 使用与前面一致的平滑方法和参数：
    # 滑动平均 + window=13 + edge padding
    process_voltage_smoothing(
        INPUT_PATH,
        OUTPUT_PATH,
        smooth_func=moving_average_smooth,
        window=13
    )