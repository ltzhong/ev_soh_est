import random
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from feature_extraction import (
    numeric_key,
    prepare_cc_processed_sequences,
    compute_ic_dv_curves_from_processed_sequences,
)


def prepare_charge_curve_sequences_from_df(
    df,
    dt_seconds=10,
    voltage_smooth_window=13,
    curve_smooth_sigma=10.0,
):
    """
    从单个充电循环 DataFrame 中提取严格一致的三类曲线输入：
    1. Charge Ah 曲线：平滑 + 单调段 + 去重后的 Voltage-Ah 序列；
    2. IC 曲线：由上述处理后序列计算，并对 dQ/dV 做高斯平滑；
    3. DV 曲线：由上述处理后序列计算，并对 dV/dQ 做高斯平滑。

    这里直接复用 feature_extraction.py 中的核心函数，保证：
    - IC / DV 曲线与 F1-F6 严格同源；
    - 保存与绘图使用的曲线就是特征提取所用的平滑曲线。
    """
    required_cols = ["voltage", "current"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        warnings.warn(f"缺少列: {missing_cols}，该循环跳过。")
        return None

    data = df.copy()
    for c in required_cols:
        data[c] = pd.to_numeric(data[c], errors="coerce")

    data = data[required_cols].dropna(how="all")
    if len(data) < 3:
        return None

    voltage_raw = data["voltage"].to_numpy(dtype=float)
    current = data["current"].to_numpy(dtype=float)

    processed = prepare_cc_processed_sequences(
        voltage_raw,
        current,
        dt_seconds,
        smooth_window=voltage_smooth_window,
    )
    ic_curve, dv_curve = compute_ic_dv_curves_from_processed_sequences(
        processed["voltage_cc_dedup"],
        processed["q_ah_cc_dedup"],
        curve_smooth_sigma=curve_smooth_sigma,
    )

    processed["ic_curve"] = ic_curve
    processed["dv_curve"] = dv_curve
    return processed


def extract_and_save_sequences(
    input_root,
    output_root,
    dt_seconds=10,
    random_seed=42,
    plots_per_vehicle=5,
    voltage_smooth_window=13,
    curve_smooth_sigma=10.0,
):
    """
    功能：
    1. 遍历各 Vehicle */charge_data/*.csv；
    2. 保存每个循环用于计算 IC/DV/F1-F6 的“处理后 Voltage-Ah 序列”；
    3. 保存平滑后的 IC / DV 曲线序列（同时保留 raw 列便于核查）；
    4. 每处理完一辆车后，立刻基于该车样本绘图；
    5. 绘图只画平滑后的 IC / DV 曲线。
    """
    input_root = Path(input_root)
    output_root = Path(output_root)

    curve_data_dir = output_root / "curve_sequences"
    plot_dir = output_root / "curve_plots"
    curve_data_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    vehicle_dirs = sorted(
        [p for p in input_root.iterdir() if p.is_dir() and p.name.startswith("Vehicle ")],
        key=lambda p: numeric_key(p.name),
    )

    if len(vehicle_dirs) == 0:
        raise FileNotFoundError(f"在 {input_root} 下未找到任何 'Vehicle *' 目录。")

    for vehicle_idx, vehicle_dir in enumerate(vehicle_dirs):
        print(f"正在处理: {vehicle_dir.name}")
        charge_dir = vehicle_dir / "charge_data"
        if not charge_dir.exists():
            print(f"  跳过 {vehicle_dir.name}: 未找到 charge_data 目录")
            continue

        vehicle_output_dir = curve_data_dir / vehicle_dir.name
        vehicle_output_dir.mkdir(parents=True, exist_ok=True)

        csv_files = sorted(
            [p for p in charge_dir.iterdir() if p.is_file() and p.suffix.lower() == ".csv"],
            key=lambda p: numeric_key(p.stem),
        )

        vehicle_samples = []

        for csv_path in csv_files:
            try:
                df = pd.read_csv(csv_path)
                seq = prepare_charge_curve_sequences_from_df(
                    df,
                    dt_seconds=dt_seconds,
                    voltage_smooth_window=voltage_smooth_window,
                    curve_smooth_sigma=curve_smooth_sigma,
                )
                if seq is None:
                    continue

                ah_df = pd.DataFrame({
                    "voltage_processed": seq["voltage_cc_dedup"],
                    "charge_ah_processed": seq["q_ah_cc_dedup"],
                })
                ah_df.to_csv(
                    vehicle_output_dir / f"{csv_path.stem}_ah.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

                overview_df = pd.DataFrame({
                    "voltage_raw": pd.Series(seq["voltage_raw"]),
                    "voltage_smooth": pd.Series(seq["voltage_smooth"]),
                    "q_ah_full": pd.Series(seq["q_ah"]),
                    "is_cc": pd.Series([
                        1 if seq["cc_start"] <= i < seq["cc_end"] else 0
                        for i in range(len(seq["voltage_raw"]))
                    ]),
                })
                overview_df.to_csv(
                    vehicle_output_dir / f"{csv_path.stem}_overview.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

                if seq["ic_curve"] is not None:
                    ic_curve = seq["ic_curve"]
                    ic_df = pd.DataFrame({
                        "v_grid": ic_curve["v_grid"],
                        "q_grid": ic_curve["q_grid"],
                        "dqdv_raw": ic_curve["dqdv_raw"],
                        "dqdv_smooth": ic_curve["dqdv_smooth"],
                        "d2qdv2": ic_curve["d2qdv2"],
                    })
                    ic_df.to_csv(
                        vehicle_output_dir / f"{csv_path.stem}_ic.csv",
                        index=False,
                        encoding="utf-8-sig",
                    )

                if seq["dv_curve"] is not None:
                    dv_curve = seq["dv_curve"]
                    dv_df = pd.DataFrame({
                        "q_grid": dv_curve["q_grid"],
                        "v_grid": dv_curve["v_grid"],
                        "dvdq_raw": dv_curve["dvdq_raw"],
                        "dvdq_smooth": dv_curve["dvdq_smooth"],
                    })
                    dv_df.to_csv(
                        vehicle_output_dir / f"{csv_path.stem}_dv.csv",
                        index=False,
                        encoding="utf-8-sig",
                    )

                vehicle_samples.append({
                    "vehicle_name": vehicle_dir.name,
                    "cycle": csv_path.stem,
                    "ah_data": (seq["voltage_cc_dedup"], seq["q_ah_cc_dedup"]),
                    "ic_curve": seq["ic_curve"],
                    "dv_curve": seq["dv_curve"],
                })

            except Exception as e:
                warnings.warn(f"处理 {csv_path} 出错: {e}")

        if vehicle_samples:
            rng = random.Random(random_seed + vehicle_idx)
            num_plots = min(plots_per_vehicle, len(vehicle_samples))
            plot_samples = rng.sample(vehicle_samples, num_plots)

            for sample in plot_samples:
                vehicle_name = sample["vehicle_name"]
                cycle = sample["cycle"]

                fig, axes = plt.subplots(1, 3, figsize=(18, 5))

                voltage_processed, q_ah_processed = sample["ah_data"]
                axes[0].plot(voltage_processed, q_ah_processed, linewidth=1.2)
                axes[0].set_title(f"Processed Charge Ah Curve ({vehicle_name} - Cycle {cycle})")
                axes[0].set_xlabel("Voltage (V)")
                axes[0].set_ylabel("Capacity (Ah)")
                axes[0].grid(True, linestyle="--", alpha=0.4)

                if sample["ic_curve"] is not None:
                    ic_curve = sample["ic_curve"]
                    axes[1].plot(ic_curve["v_grid"], ic_curve["dqdv_smooth"], linewidth=1.2)
                    axes[1].set_title("Smoothed IC Curve (dQ/dV)")
                    axes[1].set_xlabel("Voltage (V)")
                    axes[1].set_ylabel("dQ/dV (Ah/V)")
                    axes[1].grid(True, linestyle="--", alpha=0.4)
                else:
                    axes[1].text(0.5, 0.5, "IC unavailable", ha="center", va="center")
                    axes[1].set_title("Smoothed IC Curve (dQ/dV)")
                    axes[1].set_axis_off()

                if sample["dv_curve"] is not None:
                    dv_curve = sample["dv_curve"]
                    axes[2].plot(dv_curve["q_grid"], dv_curve["dvdq_smooth"], linewidth=1.2)
                    axes[2].set_title("Smoothed DV Curve (dV/dQ)")
                    axes[2].set_xlabel("Capacity (Ah)")
                    axes[2].set_ylabel("dV/dQ (V/Ah)")
                    axes[2].grid(True, linestyle="--", alpha=0.4)
                else:
                    axes[2].text(0.5, 0.5, "DV unavailable", ha="center", va="center")
                    axes[2].set_title("Smoothed DV Curve (dV/dQ)")
                    axes[2].set_axis_off()

                plt.tight_layout()
                plot_path = plot_dir / f"sample_{vehicle_name}_{cycle}.png"
                plt.savefig(plot_path, dpi=150)
                plt.close()
                print(f"已保存样本图: {plot_path.name}")


if __name__ == "__main__":
    script_dir = Path(__file__).parent.absolute()

    INPUT_PATH = script_dir / "../../dataset/dataset2"
    OUTPUT_PATH = script_dir / "../data2_analysis"
    DT_SECONDS = 10

    extract_and_save_sequences(
        INPUT_PATH,
        OUTPUT_PATH,
        dt_seconds=DT_SECONDS,
        random_seed=42,
        plots_per_vehicle=5,
        voltage_smooth_window=13,
        curve_smooth_sigma=10.0,
    )
