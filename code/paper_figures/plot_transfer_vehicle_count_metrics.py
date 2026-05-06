import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def configure_chinese_font():
    candidates = ["SimSun", "Songti SC", "Microsoft YaHei", "SimHei"]
    available = {f.name for f in mpl.font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return "DejaVu Sans"


def main():
    train_vehicle_counts = np.array([1, 2, 4, 6, 8, 10])
    mae = np.array([1.50, 1.25, 1.24, 1.18, 1.18, 1.10])
    rmse = np.array([2.09, 1.70, 1.73, 1.66, 1.62, 1.51])

    out_dir = Path(__file__).resolve().parent
    png_path = out_dir / "transfer_vehicle_count_mae_rmse_curve.png"
    pdf_path = out_dir / "transfer_vehicle_count_mae_rmse_curve.pdf"
    zh_font = configure_chinese_font()

    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(3.45, 2.28), dpi=600)

    ax.axvspan(0.8, 2.0, color="#DCE9F5", alpha=0.62, lw=0, zorder=0)
    ax.axvspan(2.0, 10.2, color="#F3F0EB", alpha=0.52, lw=0, zorder=0)

    ax.plot(
        train_vehicle_counts,
        mae,
        color="#4C78A8",
        marker="o",
        markersize=4.2,
        markerfacecolor="white",
        markeredgewidth=1.0,
        linewidth=1.35,
        label="MAE",
    )
    ax.plot(
        train_vehicle_counts,
        rmse,
        color="#C0847A",
        marker="s",
        markersize=4.0,
        markerfacecolor="white",
        markeredgewidth=1.0,
        linewidth=1.35,
        label="RMSE",
    )

    ax.annotate(
        "快速适配",
        xy=(1.45, 2.13),
        ha="center",
        va="center",
        fontsize=7.2,
        color="#4B647A",
        fontfamily=zh_font,
    )
    ax.annotate(
        "缓慢改善",
        xy=(6.2, 2.13),
        ha="center",
        va="center",
        fontsize=7.2,
        color="#806E65",
        fontfamily=zh_font,
    )

    ax.set_xlabel("微调车辆数量", fontfamily=zh_font)
    ax.set_ylabel("误差/%", fontfamily=zh_font)
    ax.set_xticks(train_vehicle_counts)
    ax.set_xlim(0.6, 10.4)
    ax.set_ylim(1.0, 2.22)
    ax.legend(frameon=False, loc="upper right", handlelength=1.8)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    ax.tick_params(axis="both", which="major", length=3.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(png_path)
    print(pdf_path)


if __name__ == "__main__":
    main()
