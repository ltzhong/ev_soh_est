from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager


def resolve_code_dir() -> Path:
    script_dir = Path(__file__).resolve().parent
    if (script_dir / "outputs_data1").exists():
        return script_dir
    if (script_dir / "code" / "outputs_data1").exists():
        return script_dir / "code"
    return script_dir


CODE_DIR = resolve_code_dir()
OUT_DIR = CODE_DIR / "paper_figures"
SCALE_TO_PERCENT = True
RANDOM_SEED = 20260428


SOURCE_METHODS: List[Tuple[str, str]] = [
    ("仅充电分支", "outputs_data1_ablation_charge_only"),
    ("仅放电分支", "outputs_data1_ablation_discharge_only"),
    ("无特征门控", "outputs_data1_ablation_no_feature_gate"),
    ("LSTM编码器", "outputs_data1_ablation_lstm_encoder"),
    ("MLP预测器", "outputs_data1_ablation_mlp_head"),
    ("所提出方法", "outputs_data1"),
]


TARGET_METHODS: List[Tuple[str, str]] = [
    ("仅充电分支", "outputs_data2_tl_ablation_charge_only"),
    ("无特征门控", "outputs_data2_tl_ablation_no_feature_gate"),
    ("LSTM编码器", "outputs_data2_tl_ablation_lstm_encoder"),
    ("MLP预测器", "outputs_data2_tl_ablation_mlp_head"),
    ("所提出方法", "outputs_data2_tl_num2"),
]


def get_font() -> Tuple[font_manager.FontProperties, font_manager.FontProperties]:
    simsun_candidates = [
        Path(r"C:\Windows\Fonts\simsun.ttc"),
        Path(r"C:\Windows\Fonts\simsun.ttf"),
        Path(r"C:\Windows\Fonts\SimSun.ttf"),
    ]
    times_candidates = [
        Path(r"C:\Windows\Fonts\times.ttf"),
        Path(r"C:\Windows\Fonts\Times New Roman.ttf"),
    ]
    chinese_font = None
    for path in simsun_candidates:
        if path.exists():
            chinese_font = font_manager.FontProperties(fname=str(path))
            break
    if chinese_font is None:
        chinese_font = font_manager.FontProperties(family="SimSun")

    english_font = None
    for path in times_candidates:
        if path.exists():
            english_font = font_manager.FontProperties(fname=str(path))
            break
    if english_font is None:
        english_font = font_manager.FontProperties(family="Times New Roman")
    return chinese_font, english_font


CHINESE_FONT, ENGLISH_FONT = get_font()


def configure_matplotlib():
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 150,
            "savefig.dpi": 600,
        }
    )


def read_metric_values(methods: Sequence[Tuple[str, str]]) -> Dict[str, Dict[str, np.ndarray]]:
    data: Dict[str, Dict[str, np.ndarray]] = {}
    for label, directory in methods:
        csv_path = CODE_DIR / directory / "test_metrics_by_vehicle.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"缺少结果文件: {csv_path}")
        df = pd.read_csv(csv_path)
        for col in ["mae", "rmse"]:
            if col not in df.columns:
                raise ValueError(f"{csv_path} 中没有 {col} 列。")
        mae = pd.to_numeric(df["mae"], errors="coerce").dropna().to_numpy(dtype=float)
        rmse = pd.to_numeric(df["rmse"], errors="coerce").dropna().to_numpy(dtype=float)
        if mae.size == 0 or rmse.size == 0:
            raise ValueError(f"{csv_path} 中没有可用 MAE/RMSE 数据。")
        if SCALE_TO_PERCENT:
            mae = mae * 100.0
            rmse = rmse * 100.0
        data[label] = {"MAE": mae, "RMSE": rmse}
    return data


def set_fonts(ax):
    for label in ax.get_xticklabels():
        label.set_fontproperties(CHINESE_FONT)
        label.set_fontsize(7)
    for label in ax.get_yticklabels():
        label.set_fontproperties(ENGLISH_FONT)
        label.set_fontsize(7)


def nice_axis_top(value: float) -> float:
    if value <= 0:
        return 1.0
    raw = value * 1.05
    if raw <= 1.2:
        step = 0.2
    elif raw <= 2.5:
        step = 0.5
    elif raw <= 5.0:
        step = 1.0
    else:
        step = 2.0
    return float(np.ceil(raw / step) * step)


def plot_grouped_bar(
    data: Dict[str, Dict[str, np.ndarray]],
    save_stem: str,
    figsize: Tuple[float, float] = (3.45, 2.35),
    y_limit: float = None,
):
    labels = list(data.keys())
    x = np.arange(len(labels), dtype=float)
    width = 0.34

    mae_mean = np.array([np.mean(data[label]["MAE"]) for label in labels])
    rmse_mean = np.array([np.mean(data[label]["RMSE"]) for label in labels])
    mae_std = np.array([np.std(data[label]["MAE"], ddof=0) for label in labels])
    rmse_std = np.array([np.std(data[label]["RMSE"], ddof=0) for label in labels])

    rng = np.random.default_rng(RANDOM_SEED)
    fig, ax = plt.subplots(figsize=figsize)

    mae_color = "#7E9BB7"
    rmse_color = "#C58A83"
    mae_edge = "#2D3E50"
    rmse_edge = "#6D3C37"

    ax.bar(
        x - width / 2,
        mae_mean,
        width=width,
        yerr=mae_std,
        capsize=2.0,
        color=mae_color,
        edgecolor="#262626",
        linewidth=0.55,
        error_kw={"elinewidth": 0.55, "capthick": 0.55, "ecolor": "#262626"},
        label="MAE",
        zorder=2,
    )
    ax.bar(
        x + width / 2,
        rmse_mean,
        width=width,
        yerr=rmse_std,
        capsize=2.0,
        color=rmse_color,
        edgecolor="#262626",
        linewidth=0.55,
        error_kw={"elinewidth": 0.55, "capthick": 0.55, "ecolor": "#262626"},
        label="RMSE",
        zorder=2,
    )

    for i, label in enumerate(labels):
        mae_values = data[label]["MAE"]
        rmse_values = data[label]["RMSE"]
        mae_jitter = rng.uniform(-0.045, 0.045, size=mae_values.size)
        rmse_jitter = rng.uniform(-0.045, 0.045, size=rmse_values.size)
        ax.scatter(
            np.full(mae_values.size, x[i] - width / 2) + mae_jitter,
            mae_values,
            s=11,
            marker="o",
            facecolor="white",
            edgecolor=mae_edge,
            linewidth=0.55,
            zorder=5,
        )
        ax.scatter(
            np.full(rmse_values.size, x[i] + width / 2) + rmse_jitter,
            rmse_values,
            s=12,
            marker="s",
            facecolor="white",
            edgecolor=rmse_edge,
            linewidth=0.55,
            zorder=5,
        )

    y_top = max(float(np.max(mae_mean + mae_std)), float(np.max(rmse_mean + rmse_std)))
    axis_top = float(y_limit) if y_limit is not None else nice_axis_top(y_top)
    ax.set_ylim(0.0, axis_top)
    ax.set_yticks(np.linspace(0.0, axis_top, 5))
    ax.set_xlim(-0.5, x[-1] + width + 0.02)
    ax.set_ylabel("误差/%", fontproperties=CHINESE_FONT, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    set_fonts(ax)

    ax.legend(
        prop=ENGLISH_FONT,
        fontsize=7,
        frameon=False,
        loc="upper right",
        ncol=1,
        handlelength=1.1,
        handletextpad=0.4,
        borderaxespad=0.25,
        labelspacing=0.2,
    )
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(axis="both", direction="in", length=2.6, width=0.65, pad=2)

    fig.tight_layout(pad=0.2)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / f"{save_stem}.png"
    pdf_path = OUT_DIR / f"{save_stem}.pdf"
    tif_path = OUT_DIR / f"{save_stem}.tif"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(tif_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path, tif_path


def print_summary(title: str, data: Dict[str, Dict[str, np.ndarray]]):
    print(f"\n{title}")
    print("-" * 78)
    for label, metrics in data.items():
        print(
            f"{label:<8s} "
            f"MAE={np.mean(metrics['MAE']):.4f}±{np.std(metrics['MAE'], ddof=0):.4f}, "
            f"RMSE={np.mean(metrics['RMSE']):.4f}±{np.std(metrics['RMSE'], ddof=0):.4f}"
        )


def main():
    configure_matplotlib()
    source_data = read_metric_values(SOURCE_METHODS)
    target_data = read_metric_values(TARGET_METHODS)

    print_summary("Source-domain ablation metrics by vehicle", source_data)
    print_summary("Target-domain transfer ablation metrics by vehicle", target_data)

    source_paths = plot_grouped_bar(
        source_data,
        save_stem="source_ablation_mae_rmse_bar",
        figsize=(3.55, 2.35),
        y_limit=1.6,
    )
    target_paths = plot_grouped_bar(
        target_data,
        save_stem="target_ablation_mae_rmse_bar",
        figsize=(3.45, 2.35),
        y_limit=3.0,
    )

    print("\nSaved figures:")
    for path in source_paths + target_paths:
        print(path)


if __name__ == "__main__":
    main()
