#!/usr/bin/env python3
"""
QM-guided VDOS mode assignment and comparison
=============================================

This script compares discrete QM harmonic vibrational modes against a continuous
MD-derived VDOS spectrum using QM-guided local spectral windows.

Main features
-------------
1. Uses QM frequencies as references.
2. Defines local VDOS windows around each QM mode.
3. Computes both:
   - VDOS centroid frequency inside each window
   - VDOS local peak frequency inside each window
4. Computes centroid- and peak-based shifts, RMSE, MAE, correlations.
5. Computes ZPE using only successfully matched modes.
6. Supports raw, Gaussian-smoothed, and Savitzky-Golay-smoothed VDOS.
7. Supports already-smoothed or Lorentzian-fitted VDOS CSV files directly.
8. Writes per-mode CSV, summary CSV, and diagnostic plots.

Recommended primary metric:
    centroid-based RMSE and centroid-based matched-mode ZPE

Recommended sensitivity metric:
    peak-based RMSE and peak-based matched-mode ZPE

Example
-------
python compare_qm_vdos_qmguided.py \
    --qm ligand_qm_modes.csv \
    --vdos ligand_nequip_vdos.csv \
    --scale 0.965 \
    --smooth gaussian \
    --smooth-sigma 2 \
    --window midpoint_capped \
    --max-half-window 100 \
    --min-freq 50 \
    --max-freq 4000 \
    --out-prefix ligand01
"""

import argparse
import os
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


CM1_TO_KCAL_MOL = 0.002859144317
CM1_TO_KJ_MOL = 0.011962656563


# ============================================================
# Optional scipy imports
# ============================================================

try:
    from scipy.ndimage import gaussian_filter1d
except Exception:
    gaussian_filter1d = None

try:
    from scipy.signal import savgol_filter
except Exception:
    savgol_filter = None

try:
    from scipy.stats import pearsonr, spearmanr, kendalltau
except Exception:
    pearsonr = None
    spearmanr = None
    kendalltau = None


# ============================================================
# Data containers
# ============================================================

@dataclass
class Metrics:
    n_total_qm: int
    n_matched: int
    n_missing: int
    rmse_centroid: float
    mae_centroid: float
    rmse_peak: float
    mae_peak: float
    pearson_centroid: float
    spearman_centroid: float
    kendall_centroid: float
    pearson_peak: float
    spearman_peak: float
    kendall_peak: float
    qm_zpe_cm1: float
    md_centroid_zpe_cm1: float
    md_peak_zpe_cm1: float
    zpe_diff_centroid_cm1: float
    zpe_diff_peak_cm1: float
    qm_zpe_kcal_mol: float
    md_centroid_zpe_kcal_mol: float
    md_peak_zpe_kcal_mol: float
    zpe_diff_centroid_kcal_mol: float
    zpe_diff_peak_kcal_mol: float
    qm_zpe_kj_mol: float
    md_centroid_zpe_kj_mol: float
    md_peak_zpe_kj_mol: float
    zpe_diff_centroid_kj_mol: float
    zpe_diff_peak_kj_mol: float


# ============================================================
# Utility functions
# ============================================================

def safe_float_array(values):
    arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    return arr[np.isfinite(arr)]


def find_column(df, user_col, candidates, label):
    """Find a column by explicit user name or by flexible keyword matching."""
    if user_col is not None:
        if user_col not in df.columns:
            raise ValueError(f"Requested {label} column '{user_col}' not found. Available columns: {list(df.columns)}")
        return user_col

    lower_map = {c.lower(): c for c in df.columns}

    # Exact lower-case match first
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]

    # Keyword containment
    for c in df.columns:
        cl = c.lower().replace(" ", "_")
        for cand in candidates:
            cand_l = cand.lower().replace(" ", "_")
            if cand_l in cl:
                return c

    raise ValueError(
        f"Could not automatically identify {label} column. "
        f"Available columns: {list(df.columns)}. Use the explicit column option."
    )


def normalize_dos(freq, dos, mode="max"):
    dos = np.array(dos, dtype=float)
    dos = np.nan_to_num(dos, nan=0.0, posinf=0.0, neginf=0.0)

    # For spectral moments, negative density is unphysical and usually comes from noise/baseline artifacts.
    dos = np.clip(dos, 0.0, None)

    if mode == "none":
        return dos

    if mode == "max":
        maxv = np.max(dos)
        if maxv > 0:
            return dos / maxv
        return dos

    if mode == "area":
        area = np.trapz(dos, freq)
        if area > 0:
            return dos / area
        return dos

    raise ValueError(f"Unknown normalization mode: {mode}")


def smooth_dos(dos, method="none", sigma=2.0, savgol_window=11, savgol_poly=3):
    dos = np.array(dos, dtype=float)

    if method == "none":
        return dos

    if method == "gaussian":
        if gaussian_filter1d is None:
            raise ImportError("scipy is required for Gaussian smoothing: pip install scipy")
        return gaussian_filter1d(dos, sigma=sigma)

    if method == "savgol":
        if savgol_filter is None:
            raise ImportError("scipy is required for Savitzky-Golay smoothing: pip install scipy")
        n = len(dos)
        if n < 5:
            return dos
        w = int(savgol_window)
        if w % 2 == 0:
            w += 1
        if w >= n:
            w = n - 1 if (n - 1) % 2 == 1 else n - 2
        if w < 5:
            return dos
        p = min(int(savgol_poly), w - 2)
        return savgol_filter(dos, window_length=w, polyorder=p)

    raise ValueError(f"Unknown smoothing method: {method}")


def trapz_positive(y, x):
    y = np.clip(np.asarray(y, dtype=float), 0.0, None)
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 0.0
    return float(np.trapz(y, x))


def correlation(x, y, method):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if len(x) < 3:
        return np.nan

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan

    try:
        if method == "pearson":
            if pearsonr is not None:
                return float(pearsonr(x, y)[0])
            return float(np.corrcoef(x, y)[0, 1])
        if method == "spearman":
            if spearmanr is None:
                return np.nan
            return float(spearmanr(x, y).correlation)
        if method == "kendall":
            if kendalltau is None:
                return np.nan
            return float(kendalltau(x, y).correlation)
    except Exception:
        return np.nan

    return np.nan


# ============================================================
# Loaders
# ============================================================

def load_qm_modes(csv_file, freq_col=None, intensity_col=None, scale=1.0, min_freq=50.0, max_freq=4000.0):
    df = pd.read_csv(csv_file)

    fcol = find_column(
        df,
        freq_col,
        candidates=[
            "Frequency_cm-1", "Frequency", "Freq", "frequency_cm1", "freq_cm1",
            "frequency_cm-1", "wavenumber", "wavenumber_cm1", "cm-1", "cm1"
        ],
        label="QM frequency"
    )

    freqs = pd.to_numeric(df[fcol], errors="coerce").to_numpy(dtype=float)

    # Optional intensity column. Not required for assignment, but preserved if present.
    intensities = None
    if intensity_col is not None:
        if intensity_col not in df.columns:
            raise ValueError(f"Requested QM intensity column '{intensity_col}' not found.")
        intensities = pd.to_numeric(df[intensity_col], errors="coerce").to_numpy(dtype=float)
    else:
        possible_intensity = []
        for c in df.columns:
            cl = c.lower()
            if "int" in cl or "ir" in cl:
                possible_intensity.append(c)
        if possible_intensity:
            try:
                intensities = pd.to_numeric(df[possible_intensity[0]], errors="coerce").to_numpy(dtype=float)
            except Exception:
                intensities = None

    freqs = freqs * scale

    valid = np.isfinite(freqs) & (freqs >= min_freq) & (freqs <= max_freq)
    freqs = freqs[valid]
    if intensities is not None and len(intensities) == len(valid):
        intensities = intensities[valid]
    else:
        intensities = np.full_like(freqs, np.nan, dtype=float)

    order = np.argsort(freqs)
    freqs = freqs[order]
    intensities = intensities[order]

    return freqs, intensities


def load_vdos(csv_file, freq_col=None, dos_col=None, min_freq=50.0, max_freq=4000.0,
              normalize="max", smooth="none", smooth_sigma=2.0, savgol_window=11, savgol_poly=3):
    df = pd.read_csv(csv_file)

    fcol = find_column(
        df,
        freq_col,
        candidates=[
            "frequency_cm1", "freq_cm1", "Frequency_cm-1", "frequency_cm-1",
            "frequency", "freq", "wavenumber", "wavenumber_cm1", "cm-1", "cm1"
        ],
        label="VDOS frequency"
    )

    dcol = find_column(
        df,
        dos_col,
        candidates=[
            "vdos", "dos", "density", "intensity", "spectrum", "power", "vacf_dos", "IR", "Absorbance"
        ],
        label="VDOS density"
    )

    freq = pd.to_numeric(df[fcol], errors="coerce").to_numpy(dtype=float)
    dos_raw = pd.to_numeric(df[dcol], errors="coerce").to_numpy(dtype=float)

    valid = np.isfinite(freq) & np.isfinite(dos_raw) & (freq >= min_freq) & (freq <= max_freq)
    freq = freq[valid]
    dos_raw = dos_raw[valid]

    order = np.argsort(freq)
    freq = freq[order]
    dos_raw = dos_raw[order]

    dos_raw = normalize_dos(freq, dos_raw, mode=normalize)
    dos_work = smooth_dos(
        dos_raw,
        method=smooth,
        sigma=smooth_sigma,
        savgol_window=savgol_window,
        savgol_poly=savgol_poly
    )
    dos_work = normalize_dos(freq, dos_work, mode=normalize)

    return freq, dos_raw, dos_work


# ============================================================
# Window construction
# ============================================================

def adaptive_half_width(qm_freq, min_half_window=50.0, frac=0.08, max_half_window=150.0):
    hw = max(min_half_window, frac * qm_freq)
    hw = min(hw, max_half_window)
    return float(hw)


def build_windows(qm_freqs, method="midpoint_capped", fixed_half_window=100.0,
                  min_half_window=50.0, adaptive_frac=0.08, max_half_window=100.0,
                  global_min=0.0, global_max=4000.0):
    qm_freqs = np.asarray(qm_freqs, dtype=float)
    n = len(qm_freqs)
    windows = []

    if n == 0:
        return windows

    midpoints = np.array([(qm_freqs[i] + qm_freqs[i + 1]) / 2.0 for i in range(n - 1)])

    for i, q in enumerate(qm_freqs):
        if method == "fixed":
            left = q - fixed_half_window
            right = q + fixed_half_window

        elif method == "adaptive":
            hw = adaptive_half_width(q, min_half_window=min_half_window,
                                     frac=adaptive_frac, max_half_window=max_half_window)
            left = q - hw
            right = q + hw

        elif method == "midpoint":
            left = global_min if i == 0 else midpoints[i - 1]
            right = global_max if i == n - 1 else midpoints[i]

        elif method == "midpoint_capped":
            # Non-overlapping midpoint boundaries, but do not allow the window to grow too large.
            left_mid = global_min if i == 0 else midpoints[i - 1]
            right_mid = global_max if i == n - 1 else midpoints[i]
            left_cap = q - max_half_window
            right_cap = q + max_half_window
            left = max(left_mid, left_cap)
            right = min(right_mid, right_cap)

            # If dense modes make a very narrow window, allow at least a small local region where possible.
            min_hw = min_half_window
            if right - left < 2 * min_hw:
                left = max(left_mid, q - min_hw)
                right = min(right_mid, q + min_hw)

        else:
            raise ValueError(f"Unknown window method: {method}")

        left = max(global_min, float(left))
        right = min(global_max, float(right))

        if right <= left:
            left = max(global_min, q - 1.0)
            right = min(global_max, q + 1.0)

        windows.append((left, right))

    return windows


# ============================================================
# Local spectral analysis
# ============================================================

def analyze_mode(freq_grid, dos_work, qm_freq, qm_intensity, window, min_points=3, min_density_abs=1e-10):
    left, right = window
    mask = (freq_grid >= left) & (freq_grid <= right)

    local_freq = np.asarray(freq_grid[mask], dtype=float)
    local_dos = np.asarray(dos_work[mask], dtype=float)
    local_dos = np.clip(np.nan_to_num(local_dos, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)

    if len(local_freq) < min_points:
        return {
            "matched": False,
            "missing_reason": "too_few_grid_points",
            "qm_freq": qm_freq,
            "qm_intensity": qm_intensity,
            "window_left": left,
            "window_right": right,
        }

    M0 = trapz_positive(local_dos, local_freq)

    if M0 <= min_density_abs:
        return {
            "matched": False,
            "missing_reason": "low_integrated_density",
            "qm_freq": qm_freq,
            "qm_intensity": qm_intensity,
            "window_left": left,
            "window_right": right,
            "integrated_density": M0,
        }

    M1 = float(np.trapz(local_freq * local_dos, local_freq) / M0)

    variance = float(np.trapz(((local_freq - M1) ** 2) * local_dos, local_freq) / M0)
    width = float(np.sqrt(max(variance, 0.0)))

    peak_idx = int(np.argmax(local_dos))
    peak_freq = float(local_freq[peak_idx])
    peak_height = float(local_dos[peak_idx])

    centroid_shift = M1 - qm_freq
    peak_shift = peak_freq - qm_freq
    centroid_minus_peak = M1 - peak_freq

    # A few robust local descriptors
    window_width = right - left
    rel_centroid_offset = centroid_minus_peak / window_width if window_width > 0 else np.nan

    return {
        "matched": True,
        "missing_reason": "",
        "qm_freq": qm_freq,
        "qm_intensity": qm_intensity,
        "md_centroid": M1,
        "md_peak_freq": peak_freq,
        "shift_centroid": centroid_shift,
        "shift_peak": peak_shift,
        "centroid_minus_peak": centroid_minus_peak,
        "integrated_density": M0,
        "peak_height": peak_height,
        "width": width,
        "window_left": left,
        "window_right": right,
        "window_width": window_width,
        "rel_centroid_offset": rel_centroid_offset,
    }


def apply_quality_flags(df, centroid_peak_tol=50.0, width_tol=100.0, low_density_quantile=0.10):
    if df.empty:
        return df

    df = df.copy()
    df["assignment_quality"] = "good"

    matched_mask = df["matched"].astype(bool)
    df.loc[~matched_mask, "assignment_quality"] = "missing"

    if matched_mask.any():
        md = df.loc[matched_mask]

        if "integrated_density" in md.columns and md["integrated_density"].notna().any():
            positive_density = md.loc[md["integrated_density"] > 0, "integrated_density"]
            if len(positive_density) > 0:
                density_cut = positive_density.quantile(low_density_quantile)
                low_density = matched_mask & (df["integrated_density"] <= density_cut)
                df.loc[low_density, "assignment_quality"] = "weak_density"

        broad = matched_mask & (df["width"].abs() > width_tol)
        df.loc[broad, "assignment_quality"] = "broad"

        asymmetric = matched_mask & (df["centroid_minus_peak"].abs() > centroid_peak_tol)
        df.loc[asymmetric, "assignment_quality"] = "broad_or_asymmetric"

        broad_asym = broad & asymmetric
        df.loc[broad_asym, "assignment_quality"] = "broad_and_asymmetric"

    return df


# ============================================================
# Metrics and ZPE
# ============================================================

def compute_metrics(df_all, n_total_qm):
    df = df_all[df_all["matched"] == True].copy()

    if len(df) == 0:
        raise ValueError("No modes were matched. Check frequency ranges, VDOS columns, or density thresholds.")

    rmse_centroid = float(np.sqrt(np.mean(df["shift_centroid"] ** 2)))
    mae_centroid = float(np.mean(np.abs(df["shift_centroid"])))
    rmse_peak = float(np.sqrt(np.mean(df["shift_peak"] ** 2)))
    mae_peak = float(np.mean(np.abs(df["shift_peak"])))

    qm_zpe_cm1 = float(0.5 * df["qm_freq"].sum())
    md_centroid_zpe_cm1 = float(0.5 * df["md_centroid"].sum())
    md_peak_zpe_cm1 = float(0.5 * df["md_peak_freq"].sum())

    zpe_diff_centroid_cm1 = md_centroid_zpe_cm1 - qm_zpe_cm1
    zpe_diff_peak_cm1 = md_peak_zpe_cm1 - qm_zpe_cm1

    metrics = Metrics(
        n_total_qm=int(n_total_qm),
        n_matched=int(len(df)),
        n_missing=int(n_total_qm - len(df)),
        rmse_centroid=rmse_centroid,
        mae_centroid=mae_centroid,
        rmse_peak=rmse_peak,
        mae_peak=mae_peak,
        pearson_centroid=correlation(df["qm_freq"], df["md_centroid"], "pearson"),
        spearman_centroid=correlation(df["qm_freq"], df["md_centroid"], "spearman"),
        kendall_centroid=correlation(df["qm_freq"], df["md_centroid"], "kendall"),
        pearson_peak=correlation(df["qm_freq"], df["md_peak_freq"], "pearson"),
        spearman_peak=correlation(df["qm_freq"], df["md_peak_freq"], "spearman"),
        kendall_peak=correlation(df["qm_freq"], df["md_peak_freq"], "kendall"),
        qm_zpe_cm1=qm_zpe_cm1,
        md_centroid_zpe_cm1=md_centroid_zpe_cm1,
        md_peak_zpe_cm1=md_peak_zpe_cm1,
        zpe_diff_centroid_cm1=float(zpe_diff_centroid_cm1),
        zpe_diff_peak_cm1=float(zpe_diff_peak_cm1),
        qm_zpe_kcal_mol=float(qm_zpe_cm1 * CM1_TO_KCAL_MOL),
        md_centroid_zpe_kcal_mol=float(md_centroid_zpe_cm1 * CM1_TO_KCAL_MOL),
        md_peak_zpe_kcal_mol=float(md_peak_zpe_cm1 * CM1_TO_KCAL_MOL),
        zpe_diff_centroid_kcal_mol=float(zpe_diff_centroid_cm1 * CM1_TO_KCAL_MOL),
        zpe_diff_peak_kcal_mol=float(zpe_diff_peak_cm1 * CM1_TO_KCAL_MOL),
        qm_zpe_kj_mol=float(qm_zpe_cm1 * CM1_TO_KJ_MOL),
        md_centroid_zpe_kj_mol=float(md_centroid_zpe_cm1 * CM1_TO_KJ_MOL),
        md_peak_zpe_kj_mol=float(md_peak_zpe_cm1 * CM1_TO_KJ_MOL),
        zpe_diff_centroid_kj_mol=float(zpe_diff_centroid_cm1 * CM1_TO_KJ_MOL),
        zpe_diff_peak_kj_mol=float(zpe_diff_peak_cm1 * CM1_TO_KJ_MOL),
    )

    return metrics


def add_zpe_columns(df):
    df = df.copy()

    df["zpe_qm_cm1"] = np.where(df["matched"], 0.5 * df["qm_freq"], np.nan)
    df["zpe_md_centroid_cm1"] = np.where(df["matched"], 0.5 * df["md_centroid"], np.nan)
    df["zpe_md_peak_cm1"] = np.where(df["matched"], 0.5 * df["md_peak_freq"], np.nan)

    df["zpe_shift_centroid_cm1"] = df["zpe_md_centroid_cm1"] - df["zpe_qm_cm1"]
    df["zpe_shift_peak_cm1"] = df["zpe_md_peak_cm1"] - df["zpe_qm_cm1"]

    for suffix, factor in [("kcal_mol", CM1_TO_KCAL_MOL), ("kj_mol", CM1_TO_KJ_MOL)]:
        df[f"zpe_qm_{suffix}"] = df["zpe_qm_cm1"] * factor
        df[f"zpe_md_centroid_{suffix}"] = df["zpe_md_centroid_cm1"] * factor
        df[f"zpe_md_peak_{suffix}"] = df["zpe_md_peak_cm1"] * factor
        df[f"zpe_shift_centroid_{suffix}"] = df["zpe_shift_centroid_cm1"] * factor
        df[f"zpe_shift_peak_{suffix}"] = df["zpe_shift_peak_cm1"] * factor

    return df


def metrics_to_dataframe(metrics, args):
    d = metrics.__dict__.copy()
    d.update({
        "qm_file": args.qm,
        "vdos_file": args.vdos,
        "qm_scale": args.scale,
        "min_freq": args.min_freq,
        "max_freq": args.max_freq,
        "smooth": args.smooth,
        "smooth_sigma": args.smooth_sigma,
        "window_method": args.window,
        "max_half_window": args.max_half_window,
        "normalization": args.normalize,
    })
    return pd.DataFrame([d])


# ============================================================
# Plotting
# ============================================================

def plot_assignment(freq, dos_raw, dos_work, df_all, out_png, title="QM-guided VDOS assignment",
                    show_raw=True, show_windows=False):
    df_matched = df_all[df_all["matched"] == True].copy()

    plt.figure(figsize=(12, 5))

    if show_raw:
        plt.plot(freq, dos_raw, lw=0.8, alpha=0.45, label="VDOS raw/input")

    plt.plot(freq, dos_work, lw=1.4, label="VDOS used for assignment")

    # QM vertical lines
    for _, row in df_all.iterrows():
        q = row["qm_freq"]
        plt.axvline(q, lw=0.6, alpha=0.25)

    # Optional windows
    if show_windows:
        ymax = np.nanmax(dos_work) if np.nanmax(dos_work) > 0 else 1.0
        for _, row in df_all.iterrows():
            plt.axvspan(row["window_left"], row["window_right"], alpha=0.04)

    if len(df_matched) > 0:
        cent_y = np.interp(df_matched["md_centroid"], freq, dos_work)
        peak_y = np.interp(df_matched["md_peak_freq"], freq, dos_work)

        plt.scatter(df_matched["md_centroid"], cent_y, s=22, marker="o", label="MD centroid")
        plt.scatter(df_matched["md_peak_freq"], peak_y, s=18, marker="x", label="MD local peak")

    plt.xlabel("Frequency (cm$^{-1}$)")
    plt.ylabel("VDOS / normalized density")
    if title:
        plt.title(title)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_png, dpi=350)
    plt.close()


def plot_scatter(df_all, out_png, mode="centroid"):
    df = df_all[df_all["matched"] == True].copy()
    if len(df) == 0:
        return

    if mode == "centroid":
        ycol = "md_centroid"
        label = "MD centroid frequency"
    elif mode == "peak":
        ycol = "md_peak_freq"
        label = "MD local peak frequency"
    else:
        raise ValueError("mode must be centroid or peak")

    x = df["qm_freq"].to_numpy(dtype=float)
    y = df[ycol].to_numpy(dtype=float)

    plt.figure(figsize=(5.5, 5.5))
    plt.scatter(x, y, s=20)
    mn = min(np.nanmin(x), np.nanmin(y))
    mx = max(np.nanmax(x), np.nanmax(y))
    plt.plot([mn, mx], [mn, mx], lw=1.0)
    plt.xlabel("QM frequency (cm$^{-1}$)")
    plt.ylabel(f"{label} (cm$^{{-1}}$)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=350)
    plt.close()


def plot_shift(df_all, out_png, mode="centroid"):
    df = df_all[df_all["matched"] == True].copy()
    if len(df) == 0:
        return

    if mode == "centroid":
        shift_col = "shift_centroid"
        ylabel = "Centroid shift (cm$^{-1}$)"
    elif mode == "peak":
        shift_col = "shift_peak"
        ylabel = "Peak shift (cm$^{-1}$)"
    else:
        raise ValueError("mode must be centroid or peak")

    plt.figure(figsize=(9, 4.5))
    plt.axhline(0.0, lw=1.0)
    plt.scatter(df["qm_freq"], df[shift_col], s=20)
    plt.xlabel("QM frequency (cm$^{-1}$)")
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_png, dpi=350)
    plt.close()


# ============================================================
# CLI
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="QM-guided comparison of QM harmonic modes and MD-derived VDOS."
    )

    p.add_argument("--qm", required=True, help="QM vibrational modes CSV.")
    p.add_argument("--vdos", required=True, help="VDOS CSV. Can be raw, smoothed, or fitted spectrum.")

    p.add_argument("--qm-freq-col", default=None, help="Explicit QM frequency column name.")
    p.add_argument("--qm-intensity-col", default=None, help="Optional explicit QM IR intensity column name.")
    p.add_argument("--vdos-freq-col", default=None, help="Explicit VDOS frequency column name.")
    p.add_argument("--vdos-dos-col", default=None, help="Explicit VDOS density/intensity column name.")

    p.add_argument("--scale", type=float, default=1.0, help="Scaling factor applied to QM frequencies. Default: 1.0")
    p.add_argument("--min-freq", type=float, default=50.0, help="Minimum frequency used in cm^-1. Default: 50")
    p.add_argument("--max-freq", type=float, default=4000.0, help="Maximum frequency used in cm^-1. Default: 4000")

    p.add_argument("--normalize", choices=["max", "area", "none"], default="max",
                   help="VDOS normalization before analysis. Default: max")

    p.add_argument("--smooth", choices=["none", "gaussian", "savgol"], default="none",
                   help="Optional smoothing applied to VDOS before assignment. Default: none")
    p.add_argument("--smooth-sigma", type=float, default=2.0,
                   help="Gaussian sigma in grid points. Default: 2")
    p.add_argument("--savgol-window", type=int, default=11,
                   help="Savitzky-Golay window length. Default: 11")
    p.add_argument("--savgol-poly", type=int, default=3,
                   help="Savitzky-Golay polynomial order. Default: 3")

    p.add_argument("--window", choices=["midpoint_capped", "midpoint", "fixed", "adaptive"],
                   default="midpoint_capped",
                   help="Window construction method. Default: midpoint_capped")
    p.add_argument("--fixed-half-window", type=float, default=100.0,
                   help="Half-window for --window fixed. Default: 100 cm^-1")
    p.add_argument("--min-half-window", type=float, default=30.0,
                   help="Minimum half-window used by adaptive/midpoint_capped. Default: 30 cm^-1")
    p.add_argument("--adaptive-frac", type=float, default=0.08,
                   help="Adaptive half-window fraction of QM frequency. Default: 0.08")
    p.add_argument("--max-half-window", type=float, default=100.0,
                   help="Maximum half-window for midpoint_capped/adaptive. Default: 100 cm^-1")

    p.add_argument("--min-density-abs", type=float, default=1e-10,
                   help="Absolute integrated density threshold for matched mode. Default: 1e-10")
    p.add_argument("--centroid-peak-tol", type=float, default=50.0,
                   help="Quality flag threshold for |centroid - peak|. Default: 50 cm^-1")
    p.add_argument("--width-tol", type=float, default=100.0,
                   help="Quality flag threshold for local spectral width. Default: 100 cm^-1")
    p.add_argument("--low-density-quantile", type=float, default=0.10,
                   help="Quality flag quantile for weak-density assignments. Default: 0.10")

    p.add_argument("--out-prefix", default="qm_vdos_comparison",
                   help="Output prefix. Default: qm_vdos_comparison")
    p.add_argument("--no-plots", action="store_true", help="Disable PNG plot generation.")
    p.add_argument("--show-windows", action="store_true", help="Show assignment windows in spectrum plot.")

    return p.parse_args()


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    qm_freqs, qm_intensities = load_qm_modes(
        args.qm,
        freq_col=args.qm_freq_col,
        intensity_col=args.qm_intensity_col,
        scale=args.scale,
        min_freq=args.min_freq,
        max_freq=args.max_freq,
    )

    if len(qm_freqs) == 0:
        raise ValueError("No QM frequencies found after filtering. Check --min-freq, --max-freq, and column names.")

    freq, dos_raw, dos_work = load_vdos(
        args.vdos,
        freq_col=args.vdos_freq_col,
        dos_col=args.vdos_dos_col,
        min_freq=args.min_freq,
        max_freq=args.max_freq,
        normalize=args.normalize,
        smooth=args.smooth,
        smooth_sigma=args.smooth_sigma,
        savgol_window=args.savgol_window,
        savgol_poly=args.savgol_poly,
    )

    if len(freq) == 0:
        raise ValueError("No VDOS data found after filtering. Check frequency range and column names.")

    windows = build_windows(
        qm_freqs,
        method=args.window,
        fixed_half_window=args.fixed_half_window,
        min_half_window=args.min_half_window,
        adaptive_frac=args.adaptive_frac,
        max_half_window=args.max_half_window,
        global_min=args.min_freq,
        global_max=args.max_freq,
    )

    rows = []
    for i, (q, inten, win) in enumerate(zip(qm_freqs, qm_intensities, windows), start=1):
        row = analyze_mode(
            freq,
            dos_work,
            qm_freq=float(q),
            qm_intensity=float(inten) if np.isfinite(inten) else np.nan,
            window=win,
            min_points=3,
            min_density_abs=args.min_density_abs,
        )
        row["mode_index"] = i
        rows.append(row)

    df_all = pd.DataFrame(rows)

    # Ensure expected columns exist even for missing rows
    expected_cols = [
        "matched", "missing_reason", "mode_index", "qm_freq", "qm_intensity",
        "md_centroid", "md_peak_freq", "shift_centroid", "shift_peak",
        "centroid_minus_peak", "integrated_density", "peak_height", "width",
        "window_left", "window_right", "window_width", "rel_centroid_offset"
    ]
    for c in expected_cols:
        if c not in df_all.columns:
            df_all[c] = np.nan

    df_all = apply_quality_flags(
        df_all,
        centroid_peak_tol=args.centroid_peak_tol,
        width_tol=args.width_tol,
        low_density_quantile=args.low_density_quantile,
    )

    df_all = add_zpe_columns(df_all)

    metrics = compute_metrics(df_all, n_total_qm=len(qm_freqs))
    summary_df = metrics_to_dataframe(metrics, args)

    modes_csv = f"{args.out_prefix}_per_mode.csv"
    summary_csv = f"{args.out_prefix}_summary.csv"

    df_all.to_csv(modes_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)

    # Save the processed VDOS used for assignment for reproducibility
    vdos_used_csv = f"{args.out_prefix}_vdos_used.csv"
    pd.DataFrame({
        "frequency_cm1": freq,
        "vdos_raw_or_input_normalized": dos_raw,
        "vdos_used_for_assignment": dos_work,
    }).to_csv(vdos_used_csv, index=False)

    if not args.no_plots:
        plot_assignment(
            freq,
            dos_raw,
            dos_work,
            df_all,
            out_png=f"{args.out_prefix}_assignment.png",
            #title=os.path.basename(args.out_prefix),
            title=None,
            show_raw=True,
            show_windows=args.show_windows,
        )
        plot_scatter(df_all, f"{args.out_prefix}_scatter_centroid.png", mode="centroid")
        plot_scatter(df_all, f"{args.out_prefix}_scatter_peak.png", mode="peak")
        plot_shift(df_all, f"{args.out_prefix}_shift_centroid.png", mode="centroid")
        plot_shift(df_all, f"{args.out_prefix}_shift_peak.png", mode="peak")

    print("\n==============================")
    print("QM-GUIDED VDOS MODE COMPARISON")
    print("==============================")
    print(f"QM modes after filtering        : {metrics.n_total_qm}")
    print(f"Matched modes                   : {metrics.n_matched}")
    print(f"Missing modes                   : {metrics.n_missing}")
    print("")
    print(f"Centroid RMSE / MAE (cm^-1)     : {metrics.rmse_centroid:.3f} / {metrics.mae_centroid:.3f}")
    print(f"Peak RMSE / MAE (cm^-1)         : {metrics.rmse_peak:.3f} / {metrics.mae_peak:.3f}")
    print("")
    print(f"Centroid Pearson/Spearman/Kendall: {metrics.pearson_centroid:.4f} / {metrics.spearman_centroid:.4f} / {metrics.kendall_centroid:.4f}")
    print(f"Peak Pearson/Spearman/Kendall    : {metrics.pearson_peak:.4f} / {metrics.spearman_peak:.4f} / {metrics.kendall_peak:.4f}")
    print("")
    print("MATCHED-MODE ZPE")
    print(f"QM ZPE                          : {metrics.qm_zpe_cm1:.3f} cm^-1  | {metrics.qm_zpe_kcal_mol:.3f} kcal/mol | {metrics.qm_zpe_kj_mol:.3f} kJ/mol")
    print(f"VDOS centroid ZPE               : {metrics.md_centroid_zpe_cm1:.3f} cm^-1  | {metrics.md_centroid_zpe_kcal_mol:.3f} kcal/mol | {metrics.md_centroid_zpe_kj_mol:.3f} kJ/mol")
    print(f"VDOS peak ZPE                   : {metrics.md_peak_zpe_cm1:.3f} cm^-1  | {metrics.md_peak_zpe_kcal_mol:.3f} kcal/mol | {metrics.md_peak_zpe_kj_mol:.3f} kJ/mol")
    print(f"Centroid ZPE difference         : {metrics.zpe_diff_centroid_cm1:.3f} cm^-1  | {metrics.zpe_diff_centroid_kcal_mol:.3f} kcal/mol | {metrics.zpe_diff_centroid_kj_mol:.3f} kJ/mol")
    print(f"Peak ZPE difference             : {metrics.zpe_diff_peak_cm1:.3f} cm^-1  | {metrics.zpe_diff_peak_kcal_mol:.3f} kcal/mol | {metrics.zpe_diff_peak_kj_mol:.3f} kJ/mol")
    print("")
    print("Written files")
    print(f"  {modes_csv}")
    print(f"  {summary_csv}")
    print(f"  {vdos_used_csv}")
    if not args.no_plots:
        print(f"  {args.out_prefix}_assignment.png")
        print(f"  {args.out_prefix}_scatter_centroid.png")
        print(f"  {args.out_prefix}_scatter_peak.png")
        print(f"  {args.out_prefix}_shift_centroid.png")
        print(f"  {args.out_prefix}_shift_peak.png")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        main()
