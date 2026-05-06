import re
import math
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "ic_peak_height",       # F1
    "ic_peak_voltage",      # F2
    "ic_peak_area",         # F3
    "ic_left_inflect_v",    # F4
    "ic_right_inflect_v",   # F5
    "dv_valley_depth",      # F6
    "v_slope",              # F7
    "v_skew",               # F8
    "v_kurt",               # F9
    "mean_v_cc",            # F10
    "var_v_cc",             # F11
    "charge_time_s",        # F12
    "charge_ah_in",         # F13
    "max_temp",             # F14
    "temp_rise_rate",       # F15
    "cc_plateau_ratio",     # F16
    "delta_v_mean",         # F17
    "delta_v_var",          # F18
    "delta_t_mean",         # F19
    "delta_t_var",          # F20
    "delta_v_sampen",       # F21
    "delta_t_sampen",       # F22
]


# ------------------ 基础工具函数 ------------------

def numeric_key(name: str):
    """
    从字符串中提取数字用于排序，例如:
    Vehicle 2 < Vehicle 10, 0002.csv < 0010.csv
    """
    nums = re.findall(r"\d+", str(name))
    return tuple(int(x) for x in nums) if nums else (math.inf, str(name))


def moving_average_smooth(x, window=13):
    """
    对原始电压序列做滑动平均平滑。
    说明：
    1. 使用 edge padding 保持输出长度与输入一致；
    2. 若存在 NaN/inf，则先按索引线性插值填补后再平滑；
    3. 平滑完成后在原始非有限值位置恢复为 NaN。
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return x.copy()

    window = int(window)
    if window <= 1 or n == 1:
        return x.copy()

    if window > n:
        window = n
    if window % 2 == 0:
        window -= 1
    if window <= 1:
        return x.copy()

    finite_mask = np.isfinite(x)
    if not np.any(finite_mask):
        return np.full_like(x, np.nan, dtype=float)

    x_filled = x.copy()
    if not np.all(finite_mask):
        idx = np.arange(n, dtype=float)
        valid_idx = idx[finite_mask]
        valid_x = x[finite_mask]
        if len(valid_x) == 1:
            x_filled[~finite_mask] = valid_x[0]
        else:
            x_filled[~finite_mask] = np.interp(idx[~finite_mask], valid_idx, valid_x)

    left = window // 2
    right = window - 1 - left
    x_pad = np.pad(x_filled, (left, right), mode="edge")
    kernel = np.ones(window, dtype=float) / float(window)
    y = np.convolve(x_pad, kernel, mode="valid")
    y[~finite_mask] = np.nan
    return y


def gaussian_smooth_1d(x, sigma=10.0, truncate=3.0):
    """
    对 IC / DV 曲线做一维高斯平滑。
    该函数仅用于曲线级平滑（dQ/dV、dV/dQ），不用于原始电压平滑。
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return x.copy()

    sigma = float(sigma)
    if sigma <= 0 or n < 3:
        return x.copy()

    finite_mask = np.isfinite(x)
    if not np.any(finite_mask):
        return np.full_like(x, np.nan, dtype=float)

    x_filled = x.copy()
    if not np.all(finite_mask):
        idx = np.arange(n, dtype=float)
        valid_idx = idx[finite_mask]
        valid_x = x[finite_mask]
        if len(valid_x) == 1:
            x_filled[~finite_mask] = valid_x[0]
        else:
            x_filled[~finite_mask] = np.interp(idx[~finite_mask], valid_idx, valid_x)

    radius = max(1, int(truncate * sigma + 0.5))
    grid = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-(grid ** 2) / (2.0 * sigma ** 2))
    kernel /= np.sum(kernel)

    x_pad = np.pad(x_filled, (radius, radius), mode="edge")
    y = np.convolve(x_pad, kernel, mode="valid")
    y[~finite_mask] = np.nan
    return y


def find_longest_non_decreasing_subsequence_indices(x):
    """
    在序列 x 中寻找最长的连续非递减子序列的起始和结束索引。
    返回 [start, end) 形式的切片区间。
    非有限值(NaN/inf)视为断点。
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return 0, 0
    if n == 1:
        return 0, 1

    best_start, best_end = 0, 1
    current_start = 0

    for i in range(1, n):
        prev_ok = np.isfinite(x[i - 1])
        curr_ok = np.isfinite(x[i])

        if (not prev_ok) or (not curr_ok) or (x[i] < x[i - 1]):
            if i - current_start > best_end - best_start:
                best_start, best_end = current_start, i
            current_start = i

    if n - current_start > best_end - best_start:
        best_start, best_end = current_start, n

    return best_start, best_end


def linear_regression_slope(x, y):
    """最小二乘线性拟合斜率。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if len(x) < 2:
        return np.nan

    x_mean = np.mean(x)
    y_mean = np.mean(y)
    denom = np.sum((x - x_mean) ** 2)
    if denom == 0:
        return np.nan

    return np.sum((x - x_mean) * (y - y_mean)) / denom


def skewness(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan
    s = np.std(x, ddof=0)
    if s == 0:
        return 0.0
    m = np.mean(x)
    return np.mean(((x - m) / s) ** 3)


def kurtosis_excess(x):
    """返回超额峰度(excess kurtosis)，正态分布为 0。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 4:
        return np.nan
    s = np.std(x, ddof=0)
    if s == 0:
        return 0.0
    m = np.mean(x)
    return np.mean(((x - m) / s) ** 4) - 3.0


def sample_entropy(x, m=2, r_ratio=0.2, max_points=2000):
    """
    样本熵 Sample Entropy.
    为避免超长序列 O(N^2) 计算过慢，长度超过 max_points 时进行等间隔下采样。
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)

    if n <= m + 1:
        return np.nan

    if n > max_points:
        step = int(math.ceil(n / max_points))
        x = x[::step]
        n = len(x)

    std = np.std(x, ddof=0)
    if std == 0:
        return 0.0

    r = r_ratio * std

    def _count(template_len):
        templates = np.array([x[i:i + template_len] for i in range(n - template_len + 1)])
        cnt = 0
        for i in range(len(templates) - 1):
            dist = np.max(np.abs(templates[i + 1:] - templates[i]), axis=1)
            cnt += np.sum(dist <= r)
        return cnt

    B = _count(m)
    A = _count(m + 1)

    if B == 0:
        return np.nan
    if A == 0:
        return float(-np.log(1.0 / (B + 1.0)))

    return float(-np.log(A / B))


def compute_capacity_ah(current, dt_seconds):
    """
    根据电流与采样间隔积分得到累计充电容量 Q(Ah)。
    - 若数据中充电电流为负值，自动翻转符号。
    - 仅保留充电方向的电流，避免异常负尖峰影响积分。
    """
    current = np.asarray(current, dtype=float)

    valid = current[np.isfinite(current)]
    if len(valid) == 0:
        return np.full_like(current, np.nan, dtype=float), np.nan, current

    current_charge = current.copy()
    if np.nanmedian(valid) < 0:
        current_charge = -current_charge
    current_charge = np.clip(current_charge, 0, None)

    q_ah = np.zeros(len(current_charge), dtype=float)
    if len(current_charge) >= 2:
        q_ah[1:] = np.cumsum(
            (current_charge[:-1] + current_charge[1:]) * 0.5 * dt_seconds / 3600.0
        )

    total_ah = q_ah[-1] if len(q_ah) > 0 else np.nan
    return q_ah, float(total_ah), current_charge


# ------------------ 充电曲线处理与 IC/DV ------------------

def deduplicate_voltage_capacity_pairs(voltage_seq, q_ah_seq):
    """
    对电压序列做相邻去重，并同步删除对应安时点。
    输入假定已经来自“平滑 + 单调段”。
    """
    voltage_seq = np.asarray(voltage_seq, dtype=float)
    q_ah_seq = np.asarray(q_ah_seq, dtype=float)

    if len(voltage_seq) != len(q_ah_seq):
        raise ValueError("voltage_seq 与 q_ah_seq 长度不一致。")

    if len(voltage_seq) == 0:
        return voltage_seq.copy(), q_ah_seq.copy()

    if len(voltage_seq) > 1:
        mask_diff = np.ones(len(voltage_seq), dtype=bool)
        mask_diff[1:] = (voltage_seq[1:] != voltage_seq[:-1])
        voltage_seq = voltage_seq[mask_diff]
        q_ah_seq = q_ah_seq[mask_diff]

    finite_mask = np.isfinite(voltage_seq) & np.isfinite(q_ah_seq)
    v_out = voltage_seq[finite_mask]
    q_out = q_ah_seq[finite_mask]

    if len(v_out) == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    return v_out, q_out


def prepare_cc_processed_sequences(voltage_raw, current, dt_seconds, smooth_window=13):
    """
    统一生成用于 IC / DV / F1-F6 的处理后序列：
    原始电压 -> 滑动平均平滑 -> 最长连续非递减恒流段 -> 相邻电压去重。
    """
    voltage_raw = np.asarray(voltage_raw, dtype=float)
    current = np.asarray(current, dtype=float)

    voltage_smooth = moving_average_smooth(voltage_raw, window=smooth_window)
    cc_start, cc_end = find_longest_non_decreasing_subsequence_indices(voltage_smooth)

    voltage_cc_smooth = voltage_smooth[cc_start:cc_end]
    voltage_cc_raw = voltage_raw[cc_start:cc_end]

    q_ah, charge_ah_in, _ = compute_capacity_ah(current, dt_seconds)
    q_ah_cc = q_ah[cc_start:cc_end]

    voltage_cc_dedup, q_ah_cc_dedup = deduplicate_voltage_capacity_pairs(
        voltage_cc_smooth, q_ah_cc
    )

    return {
        "voltage_raw": voltage_raw,
        "voltage_smooth": voltage_smooth,
        "q_ah": q_ah,
        "cc_start": cc_start,
        "cc_end": cc_end,
        "voltage_cc_smooth": voltage_cc_smooth,
        "voltage_cc_raw": voltage_cc_raw,
        "q_ah_cc": q_ah_cc,
        "voltage_cc_dedup": voltage_cc_dedup,
        "q_ah_cc_dedup": q_ah_cc_dedup,
        "charge_ah_in": float(charge_ah_in),
    }


def _make_degenerate_ic_curve(v0=0.0, q0=0.0):
    return {
        "v_grid": np.array([float(v0)], dtype=float),
        "q_grid": np.array([float(q0)], dtype=float),
        "dqdv_raw": np.array([0.0], dtype=float),
        "dqdv_smooth": np.array([0.0], dtype=float),
        "d2qdv2": np.array([0.0], dtype=float),
    }


def _make_degenerate_dv_curve(q0=0.0, v0=0.0):
    return {
        "q_grid": np.array([float(q0)], dtype=float),
        "v_grid": np.array([float(v0)], dtype=float),
        "dvdq_raw": np.array([0.0], dtype=float),
        "dvdq_smooth": np.array([0.0], dtype=float),
        "d_dvdq_dq": np.array([0.0], dtype=float),
    }


def compute_ic_dv_curves_from_processed_sequences(
    voltage_cc_dedup,
    q_ah_cc_dedup,
    curve_smooth_sigma=10.0,
):
    """
    严格基于“平滑 + 单调段 + 去重后”的 Voltage-Ah 序列计算 IC / DV 曲线。

    返回:
    - ic_curve: {v_grid, q_grid, dqdv_raw, dqdv_smooth, d2qdv2}
    - dv_curve: {q_grid, v_grid, dvdq_raw, dvdq_smooth, d_dvdq_dq}
    """
    voltage_cc_dedup = np.asarray(voltage_cc_dedup, dtype=float)
    q_ah_cc_dedup = np.asarray(q_ah_cc_dedup, dtype=float)

    mask = np.isfinite(voltage_cc_dedup) & np.isfinite(q_ah_cc_dedup)
    v_s = voltage_cc_dedup[mask]
    q_s = q_ah_cc_dedup[mask]

    if len(v_s) == 0:
        return _make_degenerate_ic_curve(0.0, 0.0), _make_degenerate_dv_curve(0.0, 0.0)

    if len(v_s) == 1 or np.ptp(v_s) < 1e-12 or np.ptp(q_s) < 1e-12:
        return _make_degenerate_ic_curve(v_s[0], q_s[0]), _make_degenerate_dv_curve(q_s[0], v_s[0])

    grid_n = min(max(len(v_s), 150), 600)

    # ---------- IC: dQ/dV ----------
    v_grid = np.linspace(v_s.min(), v_s.max(), grid_n)
    q_grid = np.interp(v_grid, v_s, q_s)
    dqdv_raw = np.gradient(q_grid, v_grid)
    dqdv_smooth = gaussian_smooth_1d(dqdv_raw, sigma=curve_smooth_sigma)
    d2qdv2 = np.gradient(dqdv_smooth, v_grid)

    ic_curve = {
        "v_grid": v_grid,
        "q_grid": q_grid,
        "dqdv_raw": dqdv_raw,
        "dqdv_smooth": dqdv_smooth,
        "d2qdv2": d2qdv2,
    }

    # ---------- DV: dV/dQ ----------
    order_q = np.argsort(q_s)
    q_sorted = q_s[order_q]
    v_sorted = v_s[order_q]
    q_unique, idx_unique_q = np.unique(q_sorted, return_index=True)
    v_unique = v_sorted[idx_unique_q]

    if len(q_unique) == 0:
        dv_curve = _make_degenerate_dv_curve(0.0, 0.0)
    elif len(q_unique) == 1 or np.ptp(q_unique) < 1e-12 or np.ptp(v_unique) < 1e-12:
        dv_curve = _make_degenerate_dv_curve(q_unique[0], v_unique[0])
    else:
        q_grid2 = np.linspace(q_unique.min(), q_unique.max(), grid_n)
        v_grid2 = np.interp(q_grid2, q_unique, v_unique)
        dvdq_raw = np.gradient(v_grid2, q_grid2)
        dvdq_smooth = gaussian_smooth_1d(dvdq_raw, sigma=curve_smooth_sigma)
        d_dvdq_dq = np.gradient(dvdq_smooth, q_grid2)

        dv_curve = {
            "q_grid": q_grid2,
            "v_grid": v_grid2,
            "dvdq_raw": dvdq_raw,
            "dvdq_smooth": dvdq_smooth,
            "d_dvdq_dq": d_dvdq_dq,
        }

    return ic_curve, dv_curve


# ------------------ 离散极值判定工具 ------------------

def _safe_finite_argmax(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0 or not np.any(np.isfinite(x)):
        return None
    return int(np.nanargmax(x))


def _safe_finite_argmin(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0 or not np.any(np.isfinite(x)):
        return None
    return int(np.nanargmin(x))


def _select_zero_crossing_candidates(derivative, mode="max"):
    """
    在离散导数序列中，通过符号变化寻找局部极值候选点。

    mode="max": 导数由正变负，对应原曲线极大值；
    mode="min": 导数由负变正，对应原曲线极小值。

    对于离散点，不要求导数恰好等于 0：
    若在相邻两点间发生符号变化，则取这两个点中“导数绝对值更接近 0”的那个点。
    """
    derivative = np.asarray(derivative, dtype=float)
    n = len(derivative)
    if n == 0:
        return []

    candidates = []
    for i in range(n - 1):
        a = derivative[i]
        b = derivative[i + 1]
        if not (np.isfinite(a) and np.isfinite(b)):
            continue

        if mode == "max":
            cond = ((a > 0 and b < 0) or (a > 0 and b == 0) or (a == 0 and b < 0))
        elif mode == "min":
            cond = ((a < 0 and b > 0) or (a < 0 and b == 0) or (a == 0 and b > 0))
        else:
            raise ValueError("mode 必须是 'max' 或 'min'。")

        if cond:
            chosen = i if abs(a) <= abs(b) else i + 1
            candidates.append(int(chosen))

    dedup = []
    seen = set()
    for idx in candidates:
        if idx not in seen:
            dedup.append(idx)
            seen.add(idx)
    return dedup


def _pick_peak_index_from_curve(y, derivative):
    """
    使用导数由正变负的离散判据寻找局部极大值点。
    若一个也找不到，则退化为曲线最大值点。
    返回: peak_idx, used_fallback
    """
    y = np.asarray(y, dtype=float)
    candidates = _select_zero_crossing_candidates(derivative, mode="max")
    finite_candidates = [idx for idx in candidates if 0 <= idx < len(y) and np.isfinite(y[idx])]

    if finite_candidates:
        best_idx = max(finite_candidates, key=lambda idx: y[idx])
        return int(best_idx), False

    fallback_idx = _safe_finite_argmax(y)
    if fallback_idx is None:
        return 0, True
    return int(fallback_idx), True


def _pick_valley_index_from_curve(y, derivative):
    """
    使用导数由负变正的离散判据寻找局部极小值点。
    若一个也找不到，则退化为曲线最小值点。
    返回: valley_idx, used_fallback
    """
    y = np.asarray(y, dtype=float)
    candidates = _select_zero_crossing_candidates(derivative, mode="min")
    finite_candidates = [idx for idx in candidates if 0 <= idx < len(y) and np.isfinite(y[idx])]

    if finite_candidates:
        best_idx = min(finite_candidates, key=lambda idx: y[idx])
        return int(best_idx), False

    fallback_idx = _safe_finite_argmin(y)
    if fallback_idx is None:
        return 0, True
    return int(fallback_idx), True


def _find_left_inflection_index_from_peak(peak_idx, d2_curve):
    """
    F4: 左拐点。
    从主峰左侧依次往前遍历，直到遇到第一个二阶导数为负值，或到达左端点；
    再在该点到主峰之间，寻找二阶导数极大值点作为左拐点。
    若主峰本身在左端点，则左拐点直接取主峰点。
    """
    d2_curve = np.asarray(d2_curve, dtype=float)
    n = len(d2_curve)
    if n == 0:
        return 0
    peak_idx = int(np.clip(peak_idx, 0, n - 1))
    if peak_idx == 0:
        return 0

    left_bound = 0
    for j in range(peak_idx - 1, -1, -1):
        if np.isfinite(d2_curve[j]) and d2_curve[j] < 0:
            left_bound = j
            break

    region = d2_curve[left_bound:peak_idx + 1]
    rel_idx = _safe_finite_argmax(region)
    if rel_idx is None:
        return peak_idx
    return int(left_bound + rel_idx)


def _find_right_inflection_index_from_peak(peak_idx, d2_curve):
    """
    F5: 右拐点。
    从主峰右侧依次往后遍历，直到遇到第一个二阶导数为正值，或到达右端点；
    再在主峰到该点之间，寻找二阶导数极小值点作为右拐点。
    若主峰本身在右端点，则右拐点直接取主峰点。
    """
    d2_curve = np.asarray(d2_curve, dtype=float)
    n = len(d2_curve)
    if n == 0:
        return 0
    peak_idx = int(np.clip(peak_idx, 0, n - 1))
    if peak_idx == n - 1:
        return n - 1

    right_bound = n - 1
    for j in range(peak_idx + 1, n):
        if np.isfinite(d2_curve[j]) and d2_curve[j] > 0:
            right_bound = j
            break

    region = d2_curve[peak_idx:right_bound + 1]
    rel_idx = _safe_finite_argmin(region)
    if rel_idx is None:
        return peak_idx
    return int(peak_idx + rel_idx)


def extract_ic_dv_features_from_curves(ic_curve, dv_curve):
    """
    从“已经平滑后的 IC / DV 曲线”中提取 F1-F6。

    规则：
    - F1/F2：先基于 d²Q/dV² 的离散符号变化寻找 IC 曲线极大值候选，
      再从中选取最大的极大值点作为主峰；若找不到任何极大值，则退化为 IC 曲线最大值点。
    - F4/F5：在主峰附近按指定局部区间规则，从 d²Q/dV² 中寻找左侧极大值点、右侧极小值点。
    - F3：左右拐点之间对平滑后的 IC 曲线积分。
    - F6：基于平滑后的 DV 曲线，使用其导数由负变正的离散判据寻找极小值候选，
      选取最小的极小值点作为主谷；若找不到任何极小值，则退化为 DV 曲线最小值点。
    """
    if ic_curve is None:
        return [np.nan] * 6

    v_grid = np.asarray(ic_curve.get("v_grid", []), dtype=float)
    dqdv_smooth = np.asarray(ic_curve.get("dqdv_smooth", []), dtype=float)
    d2qdv2 = np.asarray(ic_curve.get("d2qdv2", []), dtype=float)

    if len(v_grid) == 0 or len(dqdv_smooth) == 0 or len(d2qdv2) == 0:
        return [np.nan] * 6

    # ---------- F1 / F2: IC 主峰 ----------
    peak_idx, _ = _pick_peak_index_from_curve(dqdv_smooth, d2qdv2)
    peak_idx = int(np.clip(peak_idx, 0, len(dqdv_smooth) - 1))

    ic_peak_height = float(dqdv_smooth[peak_idx]) if np.isfinite(dqdv_smooth[peak_idx]) else 0.0
    ic_peak_voltage = float(v_grid[peak_idx]) if np.isfinite(v_grid[peak_idx]) else float(v_grid[0])

    # ---------- F4 / F5: 左右拐点 ----------
    if peak_idx == 0:
        left_idx = peak_idx
        right_idx = _find_right_inflection_index_from_peak(peak_idx, d2qdv2)
    elif peak_idx == len(v_grid) - 1:
        left_idx = _find_left_inflection_index_from_peak(peak_idx, d2qdv2)
        right_idx = peak_idx
    else:
        left_idx = _find_left_inflection_index_from_peak(peak_idx, d2qdv2)
        right_idx = _find_right_inflection_index_from_peak(peak_idx, d2qdv2)

    left_idx = int(np.clip(left_idx, 0, len(v_grid) - 1))
    right_idx = int(np.clip(right_idx, 0, len(v_grid) - 1))
    if left_idx > right_idx:
        left_idx, right_idx = right_idx, left_idx

    ic_left_inflect_v = float(v_grid[left_idx]) if np.isfinite(v_grid[left_idx]) else float(v_grid[peak_idx])
    ic_right_inflect_v = float(v_grid[right_idx]) if np.isfinite(v_grid[right_idx]) else float(v_grid[peak_idx])

    # ---------- F3: 主峰包络面积 ----------
    if right_idx > left_idx:
        ic_peak_area = float(np.trapz(dqdv_smooth[left_idx:right_idx + 1], v_grid[left_idx:right_idx + 1]))
    else:
        ic_peak_area = 0.0

    # ---------- F6: DV 主谷深度 ----------
    dv_valley_depth = np.nan
    if dv_curve is not None:
        dvdq_smooth = np.asarray(dv_curve.get("dvdq_smooth", []), dtype=float)
        d_dvdq_dq = np.asarray(dv_curve.get("d_dvdq_dq", []), dtype=float)

        if len(dvdq_smooth) > 0:
            valley_idx, _ = _pick_valley_index_from_curve(dvdq_smooth, d_dvdq_dq)
            valley_idx = int(np.clip(valley_idx, 0, len(dvdq_smooth) - 1))
            if np.isfinite(dvdq_smooth[valley_idx]):
                dv_valley_depth = float(dvdq_smooth[valley_idx])

        if not np.isfinite(dv_valley_depth):
            fallback_idx = _safe_finite_argmin(dvdq_smooth) if len(dvdq_smooth) > 0 else None
            if fallback_idx is not None:
                dv_valley_depth = float(dvdq_smooth[fallback_idx])
            else:
                dv_valley_depth = 0.0

    return [
        float(ic_peak_height),
        float(ic_peak_voltage),
        float(ic_peak_area),
        float(ic_left_inflect_v),
        float(ic_right_inflect_v),
        float(dv_valley_depth),
    ]


def extract_ic_dv_features(voltage_cc_s, q_ah_cc, curve_smooth_sigma=10.0):
    """
    兼容接口：
    输入为“恒流段平滑电压 + 对应安时”，本函数内部会先做相邻去重，
    然后计算并平滑 IC / DV 曲线，最后从平滑后曲线提取 F1-F6。
    """
    voltage_cc_s = np.asarray(voltage_cc_s, dtype=float)
    q_ah_cc = np.asarray(q_ah_cc, dtype=float)
    v_dedup, q_dedup = deduplicate_voltage_capacity_pairs(voltage_cc_s, q_ah_cc)
    ic_curve, dv_curve = compute_ic_dv_curves_from_processed_sequences(
        v_dedup,
        q_dedup,
        curve_smooth_sigma=curve_smooth_sigma,
    )
    return extract_ic_dv_features_from_curves(ic_curve, dv_curve)


# ------------------ 充电特征提取 ------------------

def extract_charge_features_from_df(df, dt_seconds):
    required_cols = ["voltage", "current", "SOC", "max_V", "min_V", "max_T", "min_T"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        warnings.warn(f"缺少列: {missing_cols}，该循环特征将填充为 NaN。")
        return [np.nan] * 22

    data = df.copy()
    for c in required_cols:
        data[c] = pd.to_numeric(data[c], errors="coerce")

    data = data[required_cols].dropna(how="all")
    if len(data) < 3:
        return [np.nan] * 22

    voltage_raw = data["voltage"].to_numpy(dtype=float)
    current = data["current"].to_numpy(dtype=float)
    max_v = data["max_V"].to_numpy(dtype=float)
    min_v = data["min_V"].to_numpy(dtype=float)
    max_t = data["max_T"].to_numpy(dtype=float)
    min_t = data["min_T"].to_numpy(dtype=float)

    processed = prepare_cc_processed_sequences(voltage_raw, current, dt_seconds, smooth_window=13)

    voltage_s = processed["voltage_smooth"]
    cc_start = processed["cc_start"]
    cc_end = processed["cc_end"]
    voltage_cc_s = processed["voltage_cc_smooth"]
    voltage_cc_raw = processed["voltage_cc_raw"]
    charge_ah_in = processed["charge_ah_in"]

    ic_curve, dv_curve = compute_ic_dv_curves_from_processed_sequences(
        processed["voltage_cc_dedup"],
        processed["q_ah_cc_dedup"],
        curve_smooth_sigma=10.0,
    )

    (
        ic_peak_height,
        ic_peak_voltage,
        ic_peak_area,
        ic_left_inflect_v,
        ic_right_inflect_v,
        dv_valley_depth,
    ) = extract_ic_dv_features_from_curves(ic_curve, dv_curve)

    time_s = np.arange(len(data), dtype=float) * dt_seconds
    time_cc = time_s[cc_start:cc_end]

    v_slope = float(linear_regression_slope(time_cc, voltage_cc_s))
    v_skew = float(skewness(voltage_s))
    v_kurt = float(kurtosis_excess(voltage_s))

    if len(voltage_cc_raw) >= 1:
        mean_v_cc = float(np.nanmean(voltage_cc_raw))
        var_v_cc = float(np.nanvar(voltage_cc_raw))
    else:
        mean_v_cc = np.nan
        var_v_cc = np.nan

    charge_time_s = float((len(data) - 1) * dt_seconds)
    max_temp = float(np.nanmax(max_t)) if np.any(np.isfinite(max_t)) else np.nan

    if np.any(np.isfinite(max_t)):
        peak_idx = int(np.nanargmax(max_t))
        if peak_idx >= 1:
            temp_rise_rate = float(
                linear_regression_slope(time_s[: peak_idx + 1], max_t[: peak_idx + 1])
            )
        else:
            temp_rise_rate = 0.0
    else:
        temp_rise_rate = np.nan

    cc_plateau_ratio = float((cc_end - cc_start) / len(data)) if len(data) > 0 else np.nan

    delta_v = max_v - min_v
    delta_t = max_t - min_t

    delta_v_mean = float(np.nanmean(delta_v)) if np.any(np.isfinite(delta_v)) else np.nan
    delta_v_var = float(np.nanvar(delta_v)) if np.any(np.isfinite(delta_v)) else np.nan
    delta_t_mean = float(np.nanmean(delta_t)) if np.any(np.isfinite(delta_t)) else np.nan
    delta_t_var = float(np.nanvar(delta_t)) if np.any(np.isfinite(delta_t)) else np.nan
    delta_v_sampen = float(sample_entropy(delta_v))
    delta_t_sampen = float(sample_entropy(delta_t))

    return [
        ic_peak_height,
        ic_peak_voltage,
        ic_peak_area,
        ic_left_inflect_v,
        ic_right_inflect_v,
        dv_valley_depth,
        v_slope,
        v_skew,
        v_kurt,
        mean_v_cc,
        var_v_cc,
        charge_time_s,
        charge_ah_in,
        max_temp,
        temp_rise_rate,
        cc_plateau_ratio,
        delta_v_mean,
        delta_v_var,
        delta_t_mean,
        delta_t_var,
        delta_v_sampen,
        delta_t_sampen,
    ]


def process_single_vehicle(vehicle_input_dir, vehicle_output_dir, dt_seconds):
    """
    处理单个 Vehicle * 目录，将其 charge_data 下所有循环 CSV 特征提取后
    输出为对应的 charge_features.csv
    """
    vehicle_input_dir = Path(vehicle_input_dir)
    vehicle_output_dir = Path(vehicle_output_dir)
    charge_data_dir = vehicle_input_dir / "charge_data"

    if not charge_data_dir.exists():
        warnings.warn(f"{charge_data_dir} 不存在，跳过。")
        return

    csv_files = sorted(
        [p for p in charge_data_dir.iterdir() if p.is_file() and p.suffix.lower() == ".csv"],
        key=lambda p: numeric_key(p.stem),
    )

    if len(csv_files) == 0:
        warnings.warn(f"{charge_data_dir} 下没有 csv 文件，跳过。")
        return

    vehicle_output_dir.mkdir(parents=True, exist_ok=True)

    feature_rows = []
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
            features = extract_charge_features_from_df(df, dt_seconds)
        except Exception as e:
            warnings.warn(f"读取或处理失败: {csv_path}，错误: {e}。该循环填充 NaN。")
            features = [np.nan] * 22

        feature_rows.append(features)

        for i, val in enumerate(features):
            if pd.isna(val):
                print(
                    f"提示: {vehicle_input_dir.name} - 循环 {csv_path.stem} 的充电特征 "
                    f"'{FEATURE_COLUMNS[i]}' 计算结果为空 (NaN)。"
                )

    feature_df = pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS)
    feature_df.to_csv(vehicle_output_dir / "charge_features.csv", index=False, encoding="utf-8-sig")


def extract_all_charge_features(input_root, output_root, dt_seconds):
    """
    批量处理:
    input_root/
        Vehicle 1/
        Vehicle 2/
        ...

    输出到:
    output_root/
        Vehicle 1/charge_features.csv
        Vehicle 2/charge_features.csv
        ...
    """
    input_root = Path(input_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    vehicle_dirs = sorted(
        [p for p in input_root.iterdir() if p.is_dir() and p.name.startswith("Vehicle ")],
        key=lambda p: numeric_key(p.name),
    )

    if len(vehicle_dirs) == 0:
        raise FileNotFoundError(f"在 {input_root} 下未找到任何 'Vehicle *' 目录。")

    for vehicle_dir in vehicle_dirs:
        out_vehicle_dir = output_root / vehicle_dir.name
        process_single_vehicle(vehicle_dir, out_vehicle_dir, dt_seconds)



# ------------------ 放电特征 ------------------

def compute_discharge_features(csv_path: Path, sample_interval_sec: float):
    """从单个放电循环 CSV 中提取 5 个特征。"""
    required_cols = [
        "voltage", "current", "max_V", "min_V", "max_T"
    ]

    df = pd.read_csv(csv_path)

    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"{csv_path} 缺少必要列: {missing_cols}")

    df = df.dropna(how="all").copy()
    if df.empty:
        return [np.nan] * 5

    for col in required_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    voltage = df["voltage"].to_numpy(dtype=float)
    current = df["current"].to_numpy(dtype=float)
    max_v = df["max_V"].to_numpy(dtype=float)
    min_v = df["min_V"].to_numpy(dtype=float)
    max_temp = df["max_T"].to_numpy(dtype=float)

    voltage_valid = voltage[np.isfinite(voltage)]
    current_valid = current[np.isfinite(current)]
    max_temp_valid = max_temp[np.isfinite(max_temp)]

    # F1-F2：电压序列均值、方差
    avg_discharge_voltage = float(np.mean(voltage_valid)) if voltage_valid.size > 0 else np.nan
    var_discharge_voltage = float(np.var(voltage_valid)) if voltage_valid.size > 0 else np.nan

    # F3：电压差序列均值（max_V - min_V）
    delta_v = max_v - min_v
    delta_v_valid = delta_v[np.isfinite(delta_v)]
    avg_delta_v = float(np.mean(delta_v_valid)) if delta_v_valid.size > 0 else np.nan

    # F4：最大温度序列均值
    avg_discharge_temp = float(np.mean(max_temp_valid)) if max_temp_valid.size > 0 else np.nan

    # F5：放电安时
    if current_valid.size >= 2:
        discharge_ah = float(np.trapz(np.abs(current_valid), dx=sample_interval_sec) / 3600.0)
    elif current_valid.size == 1:
        discharge_ah = float(abs(current_valid[0]) * sample_interval_sec / 3600.0)
    else:
        discharge_ah = np.nan

    return [
        avg_discharge_voltage,
        var_discharge_voltage,
        avg_delta_v,
        avg_discharge_temp,
        discharge_ah,
    ]


def extract_discharge_features(input_root: str, output_root: str, sample_interval_sec: float):
    """
    遍历输入目录下所有 Vehicle * 的 discharge_data，
    提取每个放电循环 CSV 的 5 个特征，并保存到对应输出目录下的 discharge_features.csv。
    """
    input_root = Path(input_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    feature_columns = [
        "avg_discharge_voltage",
        "var_discharge_voltage",
        "avg_delta_v",
        "avg_discharge_temp",
        "discharge_ah",
    ]

    vehicle_dirs = [p for p in input_root.iterdir() if p.is_dir() and p.name.startswith("Vehicle ")]

    def vehicle_sort_key(path_obj: Path):
        name = path_obj.name.replace("Vehicle ", "").strip()
        return int(name) if name.isdigit() else name

    vehicle_dirs = sorted(vehicle_dirs, key=vehicle_sort_key)

    for vehicle_dir in vehicle_dirs:
        discharge_dir = vehicle_dir / "discharge_data"
        if not discharge_dir.exists() or not discharge_dir.is_dir():
            print(f"跳过 {vehicle_dir}：未找到 discharge_data 目录")
            continue

        output_vehicle_dir = output_root / vehicle_dir.name
        output_vehicle_dir.mkdir(parents=True, exist_ok=True)

        output_csv_path = output_vehicle_dir / "discharge_features.csv"

        csv_files = [p for p in discharge_dir.glob("*.csv") if p.stem.isdigit()]
        csv_files = sorted(csv_files, key=lambda x: int(x.stem))

        features_all = []
        for csv_file in csv_files:
            try:
                features = compute_discharge_features(csv_file, sample_interval_sec)
            except Exception as e:
                print(f"处理文件失败: {csv_file}，错误: {e}")
                features = [np.nan] * 5

            for i, val in enumerate(features):
                if pd.isna(val):
                    print(
                        f"提示: {vehicle_dir.name} - 循环 {csv_file.stem} 的放电特征 "
                        f"'{feature_columns[i]}' 计算结果为空 (NaN)。"
                    )
                    features[i] = 0.0

            features_all.append(features)

        features_df = pd.DataFrame(features_all, columns=feature_columns)
        features_df.to_csv(output_csv_path, index=False, encoding="utf-8-sig")
        print(f"已保存: {output_csv_path}")


# ------------------ 里程特征（仅保留总行驶里程） ------------------

def extract_mileage_features(input_root: str, output_root: str):
    """
    遍历输入目录下所有 Vehicle * 目录，结合 mileage.csv 提取 mileage_features.csv。

    仅保留：
    - total_mileage
    """
    input_root = Path(input_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    feature_columns = [
        "total_mileage",
    ]

    vehicle_dirs = [p for p in input_root.iterdir() if p.is_dir() and p.name.startswith("Vehicle ")]

    def vehicle_sort_key(path_obj: Path):
        suffix = path_obj.name.replace("Vehicle ", "").strip()
        return int(suffix) if suffix.isdigit() else suffix

    vehicle_dirs = sorted(vehicle_dirs, key=vehicle_sort_key)

    for vehicle_dir in vehicle_dirs:
        mileage_csv_path = vehicle_dir / "mileage.csv"
        charge_data_dir = vehicle_dir / "charge_data"

        if not mileage_csv_path.exists():
            print(f"跳过 {vehicle_dir}：未找到 mileage.csv")
            continue

        if not charge_data_dir.exists() or not charge_data_dir.is_dir():
            print(f"跳过 {vehicle_dir}：未找到 charge_data 目录")
            continue

        try:
            mileage_df = pd.read_csv(mileage_csv_path)
        except Exception as e:
            print(f"读取失败: {mileage_csv_path}，错误: {e}")
            continue

        if "mileage" not in mileage_df.columns:
            print(f"跳过 {vehicle_dir}：mileage.csv 中缺少 'mileage' 列")
            continue

        mileage_series = pd.to_numeric(mileage_df["mileage"], errors="coerce")
        num_cycles = len(mileage_series)

        charge_files = [p for p in charge_data_dir.glob("*.csv") if p.stem.isdigit()]
        charge_files = sorted(charge_files, key=lambda x: int(x.stem))

        if len(charge_files) != num_cycles:
            print(
                f"警告: {vehicle_dir.name} 中 mileage.csv 行数({num_cycles}) "
                f"与 charge_data 文件数({len(charge_files)}) 不一致，将按较小长度对齐处理"
            )

        valid_len = min(num_cycles, len(charge_files))
        if valid_len == 0:
            print(f"跳过 {vehicle_dir}：无有效循环数据")
            continue

        mileage_series = mileage_series.iloc[:valid_len].reset_index(drop=True)
        charge_files = charge_files[:valid_len]

        total_mileage_list = mileage_series.tolist()

        for i in range(valid_len):
            if pd.isna(total_mileage_list[i]):
                print(f"提示: {vehicle_dir.name} - 循环 {charge_files[i].stem} 的里程特征 'total_mileage' 计算结果为空 (NaN)。")

        features_df = pd.DataFrame({
            "total_mileage": total_mileage_list,
        }, columns=feature_columns)

        output_vehicle_dir = output_root / vehicle_dir.name
        output_vehicle_dir.mkdir(parents=True, exist_ok=True)

        output_csv_path = output_vehicle_dir / "mileage_features.csv"
        features_df.to_csv(output_csv_path, index=False, encoding="utf-8-sig")
        print(f"已保存: {output_csv_path}")


# ------------------ 复制 SOH ------------------

def copy_soh_files(input_root: str, output_root: str):
    """
    将输入目录下每个 Vehicle * 目录中的 SOH.csv 复制到输出目录下对应的 Vehicle * 目录中。
    """
    input_root = Path(input_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    vehicle_dirs = [p for p in input_root.iterdir() if p.is_dir() and p.name.startswith("Vehicle ")]

    def vehicle_sort_key(path_obj: Path):
        suffix = path_obj.name.replace("Vehicle ", "").strip()
        return int(suffix) if suffix.isdigit() else suffix

    vehicle_dirs = sorted(vehicle_dirs, key=vehicle_sort_key)

    for vehicle_dir in vehicle_dirs:
        src_soh_path = vehicle_dir / "SOH.csv"

        if not src_soh_path.exists():
            print(f"跳过 {vehicle_dir}：未找到 SOH.csv")
            continue

        dst_vehicle_dir = output_root / vehicle_dir.name
        dst_vehicle_dir.mkdir(parents=True, exist_ok=True)

        dst_soh_path = dst_vehicle_dir / "SOH.csv"

        try:
            shutil.copy2(src_soh_path, dst_soh_path)
            print(f"已复制: {src_soh_path} -> {dst_soh_path}")
        except Exception as e:
            print(f"复制失败: {src_soh_path}，错误: {e}")


if __name__ == "__main__":
    script_dir = Path(__file__).parent.absolute()

    input_root = script_dir / "../../dataset/dataset3"
    output_root = script_dir / "../data3_features"
    dt_seconds = 10

    # 1. 提取充电特征 (F1-F22)
    # extract_all_charge_features(input_root, output_root, dt_seconds)

    # 2. 提取里程特征 (F23-F24)
    extract_mileage_features(input_root, output_root)

    # 3. 提取放电特征（5列）
    # extract_discharge_features(input_root, output_root, dt_seconds)

    # 4. 复制 SOH 文件
    # copy_soh_files(input_root, output_root)
