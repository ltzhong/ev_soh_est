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
    ("无门控模块", "outputs_data1_ablation_no_feature_gate"),
    ("LSTM编码", "outputs_data1_ablation_lstm_encoder"),
    ("MLP预测头", "outputs_data1_ablation_mlp_head"),
    ("所提方法", "outputs_data1"),
]


TARGET_METHODS: List[Tuple[str, str]] = [
    ("仅充电分支", "outputs_data2_tl_ablation_charge_only"),
    ("无门控模块", "outputs_data2_tl_ablation_no_feature_gate"),
    ("LSTM编码", "outputs_data2_tl_ablation_lstm_encoder"),
    ("MLP预测头", "outputs_data2_tl_ablation_mlp_head"),
    ("所提方法", "outputs_data2_tl_num2"),
]


def get_font() -> Tuple[font_manager.FontProperties, font_manager.FontProperties]:
    simsun_candidates = [
        Path(r"C:\Windows\Fonts\simsun.ttc"),
        Path(r"C:\Windows\Fonts\simsun.ttf"),
        Path(r"C:\Windows\Fonts\SimSun.ttf"),
    ]
    times_candidates = [
        Path(r"C:\Windows\Fonts\times.ttf"),
        Path(r"C:\Windows\Fonts\timesbd.ttf"),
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


def read_mae_values(methods: Sequence[Tuple[str, str]]) -> Dict[str, np.ndarray]:
    data: Dict[str, np.ndarray] = {}
    for label, directory in methods:
        csv_path = CODE_DIR / directory / "test_metrics_by_vehicle.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"缺少结果文件: {csv_path}")

        df = pd.read_csv(csv_path)
        if "mae" not in df.columns:
            raise ValueError(f"{csv_path} 中没有 mae 列。")

        values = pd.to_numeric(df["mae"], errors="coerce").dropna().to_numpy(dtype=float)
        if values.size == 0:
            raise ValueError(f"{csv_path} 中没有可用 MAE 数据。")

        if SCALE_TO_PERCENT:
            values = values * 100.0

        if values.size != 4:
            print(f"[Warning] {label} 包含 {values.size} 个车辆 MAE 值，不是预期的 4 个。")
        data[label] = values
    return data


def violin_input(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size > 1 and np.allclose(values, values[0]):
        eps = 1e-6 if SCALE_TO_PERCENT else 1e-8
        return values + np.linspace(-eps, eps, values.size)
    return values


def set_tick_font(ax):
    for label in ax.get_xticklabels():
        label.set_fontproperties(CHINESE_FONT)
        label.set_fontsize(8)
    for label in ax.get_yticklabels():
        label.set_fontproperties(ENGLISH_FONT)
        label.set_fontsize(8)


def print_summary(name: str, data: Dict[str, np.ndarray]):
    print(f"\n{name}")
    print("-" * 72)
    for label, values in data.items():
        print(
            f"{label:<12s} "
            f"mean={np.mean(values):.4f}, "
            f"std={np.std(values, ddof=0):.4f}, "
            f"min={np.min(values):.4f}, "
            f"max={np.max(values):.4f}"
        )


def plot_violin(
    data: Dict[str, np.ndarray],
    save_stem: str,
    figsize: Tuple[float, float],
):
    labels = list(data.keys())
    positions = np.arange(1, len(labels) + 1)
    plot_values = [violin_input(data[label]) for label in labels]

    ablation_colors = ["#6F89A7", "#8FA7BD", "#7A9D98", "#A99B84", "#A58DA5"]
    proposed_color = "#C66B5A"
    colors = ablation_colors[: len(labels)]
    colors[-1] = proposed_color

    rng = np.random.default_rng(RANDOM_SEED)
    fig, ax = plt.subplots(figsize=figsize)

    parts = ax.violinplot(
        plot_values,
        positions=positions,
        widths=0.72,
        showmeans=False,
        showmedians=True,
        showextrema=True,
    )

    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor("#333333")
        body.set_linewidth(0.8)
        body.set_alpha(0.72)

    for key in ["cbars", "cmins", "cmaxes", "cmedians"]:
        if key in parts:
            parts[key].set_edgecolor("#333333")
            parts[key].set_linewidth(0.9 if key == "cmedians" else 0.7)

    for pos, label in zip(positions, labels):
        values = data[label]
        jitter = rng.normal(loc=0.0, scale=0.035, size=values.size)
        ax.scatter(
            np.full(values.size, pos) + jitter,
            values,
            s=18,
            facecolors="white",
            edgecolors="#2F2F2F",
            linewidths=0.6,
            zorder=3,
        )
        ax.scatter(
            [pos],
            [float(np.mean(values))],
            marker="D",
            s=20,
            color="#1F1F1F",
            linewidths=0.0,
            zorder=4,
        )

    ax.set_xlim(0.35, len(labels) + 0.65)
    y_max = max(float(np.max(v)) for v in data.values())
    ax.set_ylim(0.0, y_max * 1.18)
    ax.set_ylabel("MAE/%" if SCALE_TO_PERCENT else "MAE", fontproperties=ENGLISH_FONT, fontsize=9)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    set_tick_font(ax)

    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="both", direction="in", length=3.0, width=0.8)

    fig.tight_layout(pad=0.35)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / f"{save_stem}.png"
    pdf_path = OUT_DIR / f"{save_stem}.pdf"
    tif_path = OUT_DIR / f"{save_stem}.tif"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(tif_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path, tif_path


def main():
    configure_matplotlib()
    source_data = read_mae_values(SOURCE_METHODS)
    target_data = read_mae_values(TARGET_METHODS)

    print_summary("Source-domain MAE by vehicle", source_data)
    print_summary("Target-domain transfer MAE by vehicle", target_data)

    source_paths = plot_violin(
        data=source_data,
        save_stem="source_ablation_mae_violin",
        figsize=(7.2, 3.0),
    )
    target_paths = plot_violin(
        data=target_data,
        save_stem="target_ablation_mae_violin",
        figsize=(6.4, 3.0),
    )

    print("\nSaved figures:")
    for path in source_paths + target_paths:
        print(path)


if __name__ == "__main__":
    main()

