import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf, pacf
import matplotlib

matplotlib.use('Qt5Agg')

def analyze_soh_window(soh_csv_path, max_lag=50):
    # 1. 加载数据
    soh = pd.read_csv(soh_csv_path).values.flatten()

    # 简单的异常值剔除或平滑（可选），这里使用原始数据
    valid_soh = soh[np.isfinite(soh)]

    fig, axes = plt.subplots(3, 1, figsize=(8, 10))

    # --- 图 1: 原始 SOH 序列 ---
    axes[0].plot(valid_soh, label="Raw SOH")
    axes[0].set_title("Raw SOH Time Series")
    axes[0].set_xlabel("Cycle")
    axes[0].set_ylabel("SOH")

    # --- 图 2: ACF 和 PACF ---
    # 计算 ACF 和 PACF
    lag_acf = acf(valid_soh, nlags=max_lag, fft=True)
    lag_pacf = pacf(valid_soh, nlags=max_lag, method='ywm')

    x = np.arange(len(lag_acf))
    axes[1].bar(x - 0.2, lag_acf, width=0.4, label='ACF (Overall Correlation)')
    axes[1].bar(x + 0.2, lag_pacf, width=0.4, label='PACF (Direct Correlation)')
    axes[1].axhline(y=0, color='black', linestyle='--')
    axes[1].axhline(y=1.96 / np.sqrt(len(valid_soh)), color='gray', linestyle='--', alpha=0.5)  # 近似 95% 置信区间
    axes[1].axhline(y=-1.96 / np.sqrt(len(valid_soh)), color='gray', linestyle='--', alpha=0.5)
    axes[1].set_title("Autocorrelation (ACF) & Partial Autocorrelation (PACF)")
    axes[1].set_xlabel("Lag (Window Size)")
    axes[1].legend()
    axes[1].set_xticks(np.arange(0, max_lag + 1, 5))

    # --- 图 3: 滚动方差与窗口的关系 ---
    windows = range(2, max_lag + 1)
    mean_rolling_stds = []
    for w in windows:
        rolling_std = pd.Series(valid_soh).rolling(window=w).std().mean()
        mean_rolling_stds.append(rolling_std)

    axes[2].plot(windows, mean_rolling_stds, marker='o')
    axes[2].set_title("Average Rolling Standard Deviation vs. Window Size")
    axes[2].set_xlabel("Window Size")
    axes[2].set_ylabel("Mean Rolling Std")
    axes[2].grid(True)

    plt.tight_layout()
    plt.show()

# 使用示例 (替换为你自己的路径)
analyze_soh_window("../data2_features/Vehicle 16/SOH.csv", max_lag=100)
