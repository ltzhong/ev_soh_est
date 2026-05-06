# -*- coding: utf-8 -*-
"""
功能说明：
1. 在 main() 中统一控制：
   - 输入数据根目录
   - 当前处理的特征文件
   - 结果保存目录
   - 相关性方法（pearson / spearman）
2. 自动遍历所有 'Vehicle *' 子目录
3. 对当前选定特征文件中的每个特征列，计算其与 SOH 的相关系数
4. 若检测到 SOH == 0，则仅在相关性分析时剔除这些对应行，不修改原始数据
5. 对所有车辆中同名特征的相关系数求平均，得到最终相关系数
6. 保存：
   - 每辆车每个特征的相关系数明细
   - 所有车辆平均相关系数
   - 相关性矩阵 csv
   - 相关性矩阵 png
"""

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def find_vehicle_dirs(data_root: Path):
    """
    查找所有名称满足 'Vehicle *'（*为数字）的子目录
    """
    if not data_root.exists():
        raise FileNotFoundError(f"输入数据目录不存在: {data_root}")

    pattern = re.compile(r"^Vehicle\s+\d+$")
    vehicle_dirs = [
        p for p in data_root.iterdir()
        if p.is_dir() and pattern.match(p.name)
    ]

    vehicle_dirs.sort(key=lambda x: int(re.findall(r"\d+", x.name)[0]))
    return vehicle_dirs


def load_vehicle_data(vehicle_dir: Path, feature_file_name: str):
    """
    读取单个车辆目录下的特征文件和 SOH 文件
    """
    feature_path = vehicle_dir / feature_file_name
    soh_path = vehicle_dir / "SOH_smooth.csv"

    if not feature_path.exists():
        raise FileNotFoundError(f"{vehicle_dir.name} 中缺少文件: {feature_file_name}")
    if not soh_path.exists():
        raise FileNotFoundError(f"{vehicle_dir.name} 中缺少文件: SOH.csv")

    feature_df = pd.read_csv(feature_path)
    soh_df = pd.read_csv(soh_path)

    if "SOH" not in soh_df.columns:
        raise ValueError(f"{vehicle_dir.name} 的 SOH.csv 中未找到 'SOH' 列")

    if len(feature_df) != len(soh_df):
        raise ValueError(
            f"{vehicle_dir.name} 中 {feature_file_name} 与 SOH.csv 行数不一致: "
            f"{len(feature_df)} != {len(soh_df)}"
        )

    return feature_df, soh_df["SOH"]


def filter_zero_soh_rows(feature_df: pd.DataFrame, soh_series: pd.Series):
    """
    仅在相关性分析时剔除 SOH == 0 或 SOH 非数值/缺失的行
    不修改原始数据文件

    返回:
        filtered_feature_df
        filtered_soh_series
        removed_count
    """
    soh_numeric = pd.to_numeric(soh_series, errors="coerce")
    valid_mask = soh_numeric.notna() & (soh_numeric != 0)

    filtered_feature_df = feature_df.loc[valid_mask].reset_index(drop=True).copy()
    filtered_soh_series = soh_numeric.loc[valid_mask].reset_index(drop=True).copy()
    removed_count = int((~valid_mask).sum())

    return filtered_feature_df, filtered_soh_series, removed_count


def safe_corr(x: pd.Series, y: pd.Series, method: str = "spearman"):
    """
    安全计算相关系数:
    - 自动转换为数值
    - 自动剔除 NaN
    - 支持 pearson / spearman
    - 若有效样本数不足或序列为常量，则返回 np.nan
    """
    method = method.lower().strip()
    if method not in ("pearson", "spearman"):
        raise ValueError("method 必须为 'pearson' 或 'spearman'")

    x_num = pd.to_numeric(x, errors="coerce")
    y_num = pd.to_numeric(y, errors="coerce")

    valid_mask = x_num.notna() & y_num.notna()
    x_valid = x_num.loc[valid_mask]
    y_valid = y_num.loc[valid_mask]

    if len(x_valid) < 2:
        return np.nan

    if x_valid.nunique(dropna=True) <= 1 or y_valid.nunique(dropna=True) <= 1:
        return np.nan

    return x_valid.corr(y_valid, method=method)


def compute_vehicle_feature_correlations(
    feature_df: pd.DataFrame,
    soh_series: pd.Series,
    method: str = "spearman"
):
    """
    计算单个车辆中当前特征文件所有特征列与 SOH 的相关系数
    在计算前先剔除 SOH == 0 的对应行

    返回:
        corr_dict: {feature_name: corr_value}
        removed_zero_soh_rows: 被剔除的行数
        remaining_rows: 剩余参与分析的行数
    """
    filtered_feature_df, filtered_soh_series, removed_zero_soh_rows = filter_zero_soh_rows(
        feature_df, soh_series
    )

    remaining_rows = len(filtered_soh_series)
    corr_dict = {}

    for col in filtered_feature_df.columns:
        corr_value = safe_corr(filtered_feature_df[col], filtered_soh_series, method=method)
        corr_dict[col] = corr_value

    return corr_dict, removed_zero_soh_rows, remaining_rows


def analyze_feature_correlations(
    data_root: Path,
    feature_file_name: str,
    method: str = "spearman"
):
    """
    遍历所有 Vehicle * 目录，计算当前特征文件中每个特征与 SOH 的相关系数，
    并对同名特征在所有车辆中的相关系数求平均
    """
    vehicle_dirs = find_vehicle_dirs(data_root)
    if not vehicle_dirs:
        raise RuntimeError(f"在目录 {data_root} 下未找到任何 'Vehicle *' 子目录")

    per_vehicle_records = []
    feature_order = []
    feature_seen = set()

    for vehicle_dir in vehicle_dirs:
        try:
            feature_df, soh_series = load_vehicle_data(vehicle_dir, feature_file_name)

            corr_dict, removed_zero_soh_rows, remaining_rows = compute_vehicle_feature_correlations(
                feature_df=feature_df,
                soh_series=soh_series,
                method=method
            )

            for col in feature_df.columns:
                if col not in feature_seen:
                    feature_seen.add(col)
                    feature_order.append(col)

            for feature_name, corr_value in corr_dict.items():
                per_vehicle_records.append({
                    "vehicle": vehicle_dir.name,
                    "feature": feature_name,
                    "correlation_with_soh": corr_value,
                    "correlation_method": method,
                    "removed_zero_soh_rows": removed_zero_soh_rows,
                    "remaining_rows_for_analysis": remaining_rows
                })

        except Exception as e:
            warnings.warn(f"跳过 {vehicle_dir.name}，原因: {e}")

    if not per_vehicle_records:
        raise RuntimeError("没有成功处理任何车辆数据，请检查输入数据是否完整且格式正确")

    per_vehicle_df = pd.DataFrame(per_vehicle_records)

    summary_df = (
        per_vehicle_df
        .groupby("feature", as_index=False)["correlation_with_soh"]
        .mean()
        .rename(columns={"correlation_with_soh": "average_correlation_with_soh"})
    )

    valid_count_df = (
        per_vehicle_df
        .dropna(subset=["correlation_with_soh"])
        .groupby("feature", as_index=False)
        .size()
        .rename(columns={"size": "valid_vehicle_count"})
    )
    summary_df = summary_df.merge(valid_count_df, on="feature", how="left")
    summary_df["valid_vehicle_count"] = summary_df["valid_vehicle_count"].fillna(0).astype(int)

    remove_stats_df = (
        per_vehicle_df
        .groupby("feature", as_index=False)[["removed_zero_soh_rows", "remaining_rows_for_analysis"]]
        .mean()
        .rename(columns={
            "removed_zero_soh_rows": "avg_removed_zero_soh_rows",
            "remaining_rows_for_analysis": "avg_remaining_rows_for_analysis"
        })
    )
    summary_df = summary_df.merge(remove_stats_df, on="feature", how="left")
    summary_df["correlation_method"] = method

    order_map = {name: idx for idx, name in enumerate(feature_order)}
    summary_df["__order__"] = summary_df["feature"].map(order_map)
    summary_df = summary_df.sort_values("__order__").drop(columns="__order__").reset_index(drop=True)

    return per_vehicle_df, summary_df


def plot_correlation_matrix(
    summary_df: pd.DataFrame,
    figure_path: Path,
    title: str,
    method: str
):
    """
    绘制“特征-SOH”相关性矩阵图
    这里只计算特征与 SOH 的相关性，因此矩阵大小为 1 x N：
        行: SOH
        列: 各个特征
    """
    if summary_df.empty:
        raise ValueError("summary_df 为空，无法绘图")

    feature_names = summary_df["feature"].tolist()
    corr_values = summary_df["average_correlation_with_soh"].to_numpy(dtype=float).reshape(1, -1)

    width = max(10, 0.7 * len(feature_names))
    height = 3.5

    fig, ax = plt.subplots(figsize=(width, height), dpi=150)
    im = ax.imshow(corr_values, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)

    ax.set_xticks(np.arange(len(feature_names)))
    ax.set_xticklabels(feature_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticks([0])
    ax.set_yticklabels(["SOH"], fontsize=10)

    for j, val in enumerate(corr_values[0]):
        text = "NaN" if np.isnan(val) else f"{val:.3f}"
        ax.text(j, 0, text, ha="center", va="center", fontsize=8, color="black")

    ax.set_title(f"{title}\nMethod: {method}", fontsize=12, pad=12)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Correlation Coefficient", rotation=90)

    plt.tight_layout()
    fig.savefig(figure_path, bbox_inches="tight")
    plt.close(fig)


def save_results(
    per_vehicle_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    save_dir: Path,
    feature_file_name: str,
    method: str
):
    """
    保存分析结果
    """
    save_dir.mkdir(parents=True, exist_ok=True)

    base_name = Path(feature_file_name).stem
    method_name = method.lower().strip()

    per_vehicle_csv = save_dir / f"{base_name}_{method_name}_per_vehicle_correlations.csv"
    summary_csv = save_dir / f"{base_name}_{method_name}_average_correlations.csv"
    matrix_csv = save_dir / f"{base_name}_{method_name}_correlation_matrix.csv"
    matrix_png = save_dir / f"{base_name}_{method_name}_correlation_matrix.png"

    per_vehicle_df.to_csv(per_vehicle_csv, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    matrix_df = pd.DataFrame(
        [summary_df["average_correlation_with_soh"].tolist()],
        index=["SOH"],
        columns=summary_df["feature"].tolist()
    )
    matrix_df.to_csv(matrix_csv, encoding="utf-8-sig")

    plot_title = f"{base_name} : Feature-SOH Correlation Matrix"
    plot_correlation_matrix(
        summary_df=summary_df,
        figure_path=matrix_png,
        title=plot_title,
        method=method_name
    )

    return {
        "per_vehicle_csv": per_vehicle_csv,
        "summary_csv": summary_csv,
        "matrix_csv": matrix_csv,
        "matrix_png": matrix_png
    }


def main():
    """
    只在这里控制:
    1. 输入数据路径
    2. 当前执行哪个特征文件
    3. 结果保存路径
    4. 相关性方法
    """

    # 1) 输入数据根目录
    data_root = Path("../data1_features")

    # 2) 当前要处理的特征文件（每次运行只处理一个）
    # 可选:
    # "charge_features.csv"
    # "discharge_features.csv"
    # "mileage_features.csv"
    current_feature_file = "discharge_features.csv"

    # 3) 结果保存目录
    save_root = Path("../correlation_analysis_smooth") / "data1_result"

    # 4) 相关性方法
    # 可选: "pearson" 或 "spearman"
    correlation_method = "spearman"

    print("开始相关性分析...")
    print(f"输入数据目录: {data_root}")
    print(f"当前处理文件: {current_feature_file}")
    print(f"结果保存目录: {save_root}")
    print(f"相关性方法: {correlation_method}")

    per_vehicle_df, summary_df = analyze_feature_correlations(
        data_root=data_root,
        feature_file_name=current_feature_file,
        method=correlation_method
    )

    result_paths = save_results(
        per_vehicle_df=per_vehicle_df,
        summary_df=summary_df,
        save_dir=save_root,
        feature_file_name=current_feature_file,
        method=correlation_method
    )

    print("\n分析完成，结果已保存:")
    for name, path in result_paths.items():
        print(f"{name}: {path}")

    print("\n平均相关系数结果预览:")
    print(summary_df)


if __name__ == "__main__":
    main()
