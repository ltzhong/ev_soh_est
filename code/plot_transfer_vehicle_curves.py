import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties, fontManager


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "paper_figures"

METHODS = [
    ("direct", "直接训练", ROOT / "outputs_data2_num2" / "test_predictions_by_vehicle", "#5B6670", (0, (5, 2))),
    ("charge_tl", "仅充电迁移", ROOT / "outputs_data2_tl_charge" / "test_predictions_by_vehicle", "#4C78A8", (0, (3, 1.5))),
    ("proposed", "所提出方法", ROOT / "outputs_data2_tl_num2" / "test_predictions_by_vehicle", "#C44E52", "solid"),
]

VEHICLES = ["Vehicle 18", "Vehicle 19"]
MAX_PLOT_POINTS = 500


def find_font_file(candidates):
    available = {Path(f.fname).stem.lower(): f.fname for f in fontManager.ttflist}
    names = {f.name.lower(): f.fname for f in fontManager.ttflist}
    for candidate in candidates:
        key = candidate.lower()
        if key in names:
            return names[key]
        if key in available:
            return available[key]
    return None


zh_font_file = find_font_file(["SimSun", "宋体", "NSimSun", "Microsoft YaHei"])
en_font_file = find_font_file(["Times New Roman", "TimesNewRomanPSMT"])


def fp(font_file, size):
    return FontProperties(fname=font_file, size=size) if font_file else FontProperties(size=size)

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    }
)


def load_prediction(vehicle):
    frames = {}
    for key, label, directory, color, linestyle in METHODS:
        csv_path = directory / f"{vehicle}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)
        df = pd.read_csv(csv_path)
        required = {"smooth_soh", "pred_soh"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"{csv_path} 缺少列: {sorted(missing)}")
        frames[key] = df[["smooth_soh", "pred_soh"]].copy()
    return frames


def align_to_reference(frames, reference_key="proposed"):
    n_ref = len(frames[reference_key])
    aligned = {}
    for key, df in frames.items():
        if len(df) < n_ref:
            raise ValueError(f"{key} 序列长度 {len(df)} 小于参考长度 {n_ref}")
        aligned[key] = df.tail(n_ref).reset_index(drop=True)
    cycles = np.arange(1, n_ref + 1)
    return aligned, cycles


def downsample(frames, cycles, max_points=MAX_PLOT_POINTS):
    if len(cycles) <= max_points:
        return frames, cycles
    indices = np.linspace(0, len(cycles) - 1, max_points, dtype=int)
    indices = np.unique(indices)
    sampled = {key: df.iloc[indices].reset_index(drop=True) for key, df in frames.items()}
    return sampled, cycles[indices]


def plot_vehicle(vehicle):
    frames = load_prediction(vehicle)
    frames, cycles = align_to_reference(frames)
    frames, cycles = downsample(frames, cycles)
    true_soh = frames["proposed"]["smooth_soh"].to_numpy(dtype=float)

    fig, (ax_top, ax_err) = plt.subplots(
        2,
        1,
        figsize=(3.25, 2.55),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.08},
    )

    ax_top.plot(cycles, true_soh, color="#1F1F1F", linewidth=0.65, label="真实SOH")

    for key, label, _, color, linestyle in METHODS:
        pred = frames[key]["pred_soh"].to_numpy(dtype=float)
        ax_top.plot(cycles, pred, color=color, linestyle=linestyle, linewidth=0.55, label=label)
        ax_err.plot(cycles, np.abs(pred - true_soh) * 100.0, color=color, linestyle=linestyle, linewidth=0.50)

    ax_top.set_ylabel("SOH", fontproperties=fp(en_font_file, 7.5))
    ax_err.set_ylabel("绝对误差/%", fontproperties=fp(zh_font_file, 7.2))
    ax_err.set_xlabel("Cycles", fontproperties=fp(en_font_file, 7.5))

    for ax in (ax_top, ax_err):
        ax.tick_params(axis="both", labelsize=6.8, width=0.75, length=2.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.8)
        ax.spines["bottom"].set_linewidth(0.8)
        ax.margins(x=0.01)

    ax_top.tick_params(labelbottom=False)
    ax_top.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.30),
        ncol=2,
        frameon=False,
        prop=fp(zh_font_file, 6.4),
        handlelength=1.8,
        columnspacing=0.7,
        handletextpad=0.4,
        borderaxespad=0.0,
    )

    vehicle_id = vehicle.replace(" ", "")
    out_base = OUTPUT_DIR / f"transfer_curve_error_{vehicle_id}"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in {
        ".png": {"dpi": 600},
        ".pdf": {},
        ".tif": {"dpi": 600},
    }.items():
        fig.savefig(out_base.with_suffix(suffix), bbox_inches="tight", pad_inches=0.02, **kwargs)
    plt.close(fig)
    return out_base.with_suffix(".png")


def main():
    outputs = [plot_vehicle(vehicle) for vehicle in VEHICLES]
    print("Saved figures:")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
