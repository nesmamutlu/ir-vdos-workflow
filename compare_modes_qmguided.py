#!/usr/bin/env python3

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# LOAD QM MODES
# ============================================================

def load_qm_modes(csv_file, scale=1.0):

    df = pd.read_csv(csv_file)

    freq_col = [c for c in df.columns if "freq" in c.lower()][0]

    freqs = df[freq_col].values * scale

    # remove imaginary / tiny modes
    freqs = freqs[freqs > 50]

    return np.sort(freqs)


# ============================================================
# LOAD VDOS
# ============================================================

def load_vdos(csv_file):

    df = pd.read_csv(csv_file)

    freq_col = [c for c in df.columns
                 if any(k in c.lower() for k in ["freq", "wave", "cm"])][0]

    dos_col = [c for c in df.columns
                if any(k in c.lower() for k in ["dos", "int", "abs"])][0]

    freq = df[freq_col].values
    dos = df[dos_col].values

    # keep physical region
    mask = (freq >= 50) & (freq <= 4000)

    freq = freq[mask]
    dos = dos[mask]

    # normalize
    dos = dos / np.max(np.abs(dos))

    return freq, dos


# ============================================================
# BUILD NON-OVERLAPPING WINDOWS
# ============================================================

def build_windows(qm_freqs):

    boundaries = []

    for i in range(len(qm_freqs) - 1):

        midpoint = 0.5 * (qm_freqs[i] + qm_freqs[i+1])
        boundaries.append(midpoint)

    windows = []

    for i, freq in enumerate(qm_freqs):

        if i == 0:
            left = max(0, freq - 100)
        else:
            left = boundaries[i-1]

        if i == len(qm_freqs)-1:
            right = freq + 100
        else:
            right = boundaries[i]

        windows.append((left, right))

    return windows


# ============================================================
# LOCAL SPECTRAL ANALYSIS
# ============================================================

def analyze_mode(freq_grid, dos, qm_freq, window):

    left, right = window

    mask = (freq_grid >= left) & (freq_grid <= right)

    local_freq = freq_grid[mask]
    local_dos = dos[mask]

    if len(local_freq) < 3:
        return None

    # integrated density
    M0 = np.trapz(local_dos, local_freq)

    if M0 < 1e-6:
        return None

    # centroid
    M1 = np.trapz(local_freq * local_dos,
                  local_freq) / M0

    # width
    variance = np.trapz(
        ((local_freq - M1)**2) * local_dos,
        local_freq
    ) / M0

    width = np.sqrt(variance)

    shift = M1 - qm_freq

    return {
        "qm_freq": qm_freq,
        "md_centroid": M1,
        "shift": shift,
        "integrated_density": M0,
        "width": width,
        "window_left": left,
        "window_right": right
    }


# ============================================================
# COMPUTE ZPE
# ============================================================

def compute_qm_zpe(qm_freqs):

    # arbitrary units
    return 0.5 * np.sum(qm_freqs)


def compute_vdos_zpe(freq, dos):

    return 0.5 * np.trapz(freq * dos, freq)


# ============================================================
# MAIN
# ============================================================

parser = argparse.ArgumentParser(
    description="QM-guided VDOS mode comparison"
)

parser.add_argument(
    "--qm",
    required=True,
    help="QM vibrational mode CSV"
)

parser.add_argument(
    "--vdos",
    required=True,
    help="VDOS CSV"
)

parser.add_argument(
    "--scale",
    type=float,
    default=1.0,
    help="QM harmonic scaling factor"
)

parser.add_argument(
    "--output",
    default="mode_comparison.csv"
)

parser.add_argument(
    "--plot",
    default="mode_assignment.png"
)

args = parser.parse_args()

# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------

qm_freqs = load_qm_modes(
    args.qm,
    scale=args.scale
)

freq_grid, dos = load_vdos(args.vdos)

# ------------------------------------------------------------
# BUILD WINDOWS
# ------------------------------------------------------------

windows = build_windows(qm_freqs)

# ------------------------------------------------------------
# ANALYZE MODES
# ------------------------------------------------------------

results = []

for qm_freq, window in zip(qm_freqs, windows):

    res = analyze_mode(
        freq_grid,
        dos,
        qm_freq,
        window
    )

    if res is not None:
        results.append(res)

# ------------------------------------------------------------
# SAVE CSV
# ------------------------------------------------------------

df = pd.DataFrame(results)

df.to_csv(args.output, index=False)

print(f"\nSaved: {args.output}")

# ------------------------------------------------------------
# RMSE
# ------------------------------------------------------------

rmse = np.sqrt(np.mean(df["shift"]**2))
mae = np.mean(np.abs(df["shift"]))

print("\n==============================")
print("MODE COMPARISON")
print("==============================")

print(f"Matched modes : {len(df)}")
print(f"RMSE (cm^-1)  : {rmse:.2f}")
print(f"MAE  (cm^-1)  : {mae:.2f}")

# ------------------------------------------------------------
# ZPE
# ------------------------------------------------------------

qm_zpe = compute_qm_zpe(qm_freqs)
vdos_zpe = compute_vdos_zpe(freq_grid, dos)

zpe_error = abs(vdos_zpe - qm_zpe)

print("\n==============================")
print("ZERO POINT ENERGY")
print("==============================")

print(f"QM ZPE        : {qm_zpe:.3f}")
print(f"VDOS ZPE      : {vdos_zpe:.3f}")
print(f"Absolute diff : {zpe_error:.3f}")

# ------------------------------------------------------------
# PLOT
# ------------------------------------------------------------

plt.figure(figsize=(10, 5))

# VDOS
plt.plot(freq_grid, dos, lw=1.5, label="VDOS")

# QM modes
for qm in qm_freqs:
    plt.axvline(qm,
                color="orange",
                alpha=0.3,
                lw=1)

# MD centroids
plt.scatter(
    df["md_centroid"],
    np.interp(df["md_centroid"], freq_grid, dos),
    color="red",
    label="MD centroids",
    zorder=5
)

plt.xlabel("Frequency (cm$^{-1}$)")
plt.ylabel("Normalized DOS")

plt.xlim(50, 4000)

plt.legend()

plt.tight_layout()

plt.savefig(args.plot, dpi=400)

print(f"\nSaved plot: {args.plot}")

plt.show()
