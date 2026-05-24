#!/usr/bin/env python3
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d


def detect_columns(df):
    freq_cols = [c for c in df.columns if any(k in c.lower() for k in ["freq", "wave", "cm"])]
    int_cols = [c for c in df.columns if any(k in c.lower() for k in ["int", "dos", "abs", "trans"])]
    if not freq_cols:
        raise ValueError(f"Could not detect frequency column in {df.columns.tolist()}")
    if not int_cols:
        raise ValueError(f"Could not detect intensity column in {df.columns.tolist()}")
    return freq_cols[0], int_cols[0]


def load_spectrum(path, xmin, xmax, smooth_sigma=1.0, invert=False, scale_x=1.0):
    df = pd.read_csv(path)
    xcol, ycol = detect_columns(df)
    x = pd.to_numeric(df[xcol], errors="coerce").to_numpy(float) * scale_x
    y = pd.to_numeric(df[ycol], errors="coerce").to_numpy(float)

    mask = np.isfinite(x) & np.isfinite(y) & (x >= xmin) & (x <= xmax)
    x = x[mask]
    y = y[mask]

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    if invert:
        y = np.nanmax(y) - y

    if smooth_sigma and smooth_sigma > 0:
        y = gaussian_filter1d(y, sigma=smooth_sigma)

    max_y = np.nanmax(np.abs(y))
    if max_y > 0:
        y = y / max_y

    return x, y


def beautify(ax):
    ax.tick_params(direction="out", length=4.5, width=1.0, pad=3)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)


def add_panel_labels(fig, axes, labels, dx=0.024, dy=0.008):
    for ax, lab in zip(axes, labels):
        pos = ax.get_position()
        fig.text(pos.x0 - dx, pos.y1 + dy, lab, ha="left", va="bottom",
                 fontsize=17, fontweight="bold")


def main():
    p = argparse.ArgumentParser(
        description="Publication-style six-panel VDOS figure using real mode positions only."
    )
    p.add_argument("--experiment", required=True)
    p.add_argument("--harmonic", required=True)
    p.add_argument("--nequip", required=True)
    p.add_argument("--per-mode", required=True)
    p.add_argument("--vdos-used", required=True)
    p.add_argument("--modes", required=True, help="CSV with real Mode and Frequency_cm-1 columns.")
    p.add_argument("--molecule-name", default="", help="Molecule name shown in panel a. Leave empty to hide.")
    p.add_argument("--molecule-formula", default="", help="Molecular formula shown in panel a. Leave empty to hide.")
    p.add_argument("--harmonic-scale", type=float, default=1.0)
    p.add_argument("--invert-experiment", action="store_true")
    p.add_argument("--xmin", type=float, default=50.0)
    p.add_argument("--xmax", type=float, default=4000.0)
    p.add_argument("--display-xmin", type=float, default=500.0)
    p.add_argument("--smooth-sigma", type=float, default=1.0)
    p.add_argument("--output", default="vdos_six_panel_real_modes_corrected.tiff")
    p.add_argument("--png", action="store_true")
    p.add_argument("--pdf", action="store_true")
    args = p.parse_args()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "axes.labelsize": 14,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "legend.fontsize": 10.5,
        "axes.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    green = "#2ca25f"
    orange = "#f28e2b"
    red = "#ef3b2c"
    blue = "#2c7fb8"
    pale_blue = "#c6dbef"
    zero_line = "#9ecae1"

    df = pd.read_csv(args.per_mode)
    df = df[df["matched"] == True].copy()
    vdos = pd.read_csv(args.vdos_used)

    modes = pd.read_csv(args.modes)
    mode_freq_col = [c for c in modes.columns if "freq" in c.lower() or "cm" in c.lower()][0]
    mode_idx_col = "Mode" if "Mode" in modes.columns else modes.columns[0]
    modes[mode_freq_col] = pd.to_numeric(modes[mode_freq_col], errors="coerce")
    modes[mode_idx_col] = pd.to_numeric(modes[mode_idx_col], errors="coerce")
    modes = modes.dropna(subset=[mode_freq_col, mode_idx_col])
    modes = modes[(modes[mode_freq_col] >= args.xmin) & (modes[mode_freq_col] <= args.xmax)].copy()

    x_exp, y_exp = load_spectrum(args.experiment, args.display_xmin, args.xmax,
                                 args.smooth_sigma, args.invert_experiment)
    x_h, y_h = load_spectrum(args.harmonic, args.display_xmin, args.xmax,
                             args.smooth_sigma, False, args.harmonic_scale)
    x_n, y_n = load_spectrum(args.nequip, args.display_xmin, args.xmax,
                             args.smooth_sigma, False)

    f = vdos["frequency_cm1"].to_numpy(float)
    raw = vdos["vdos_raw_or_input_normalized"].to_numpy(float)
    used = vdos["vdos_used_for_assignment"].to_numpy(float)

    fig, axs = plt.subplots(3, 2, figsize=(16.8, 14.6), constrained_layout=False)
    fig.subplots_adjust(left=0.080, right=0.985, top=0.952, bottom=0.070,
                        hspace=0.56, wspace=0.30)

    # a) Stacked spectra. Correct: each spectrum normalized before offset.
    ax = axs[0, 0]
    offset = 1.15
    ax.plot(x_exp, y_exp, lw=1.75, color=green, label="Experiment")
    ax.plot(x_h, y_h + offset, lw=1.75, color=orange, label="Harmonic QM")
    ax.plot(x_n, y_n + 2 * offset, lw=1.75, color=red, label="NequIP")
    ax.set_xlim(args.display_xmin, args.xmax)
    ax.set_ylim(-0.16, 3.62)
    ax.set_xlabel(r"Frequency (cm$^{-1}$)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_yticks([])
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.035),
              ncol=3, handlelength=2.0, columnspacing=1.3, borderaxespad=0.0)
    # Optional molecule annotation. It is not hard-coded.
    if args.molecule_name or args.molecule_formula:
        molecule_text = "\n".join([t for t in [args.molecule_name, args.molecule_formula] if t])
        ax.text(0.54, 0.88, molecule_text,
                transform=ax.transAxes, fontsize=13.5, ha="center", va="center",
                style="italic",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                          alpha=0.97, edgecolor="none"))
    beautify(ax)

    # b) Correct real mode positions. No guessed vibration categories.
    ax = axs[0, 1]
    ax.plot(f, raw, lw=0.75, color=pale_blue, alpha=0.60, label="VDOS raw/input")
    ax.plot(f, used, lw=1.55, color=orange, label="VDOS used")
    for _, r in modes.iterrows():
        ax.axvline(float(r[mode_freq_col]), color=pale_blue, lw=0.65, alpha=0.45, zorder=0)

    ax.scatter(df["md_centroid"], np.interp(df["md_centroid"], f, used),
               s=22, color=blue, label="MD centroid", zorder=3)
    ax.scatter(df["md_peak_freq"], np.interp(df["md_peak_freq"], f, used),
               s=28, marker="x", color=red, label="MD local peak", zorder=3)
    ax.set_xlim(args.xmin, args.xmax)
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlabel(r"Frequency (cm$^{-1}$)")
    ax.set_ylabel("VDOS / normalized density")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.035),
              ncol=2, handlelength=1.6, columnspacing=1.2, borderaxespad=0.0)
    beautify(ax)

    # c) Peak shift
    ax = axs[1, 0]
    ax.axhline(0, lw=1.05, color=zero_line)
    ax.scatter(df["qm_freq"], df["shift_peak"], s=24, color=blue, edgecolor="none")
    ax.set_xlim(args.xmin, args.xmax)
    ax.set_ylim(-80, 80)
    ax.set_xlabel(r"QM frequency (cm$^{-1}$)")
    ax.set_ylabel(r"Peak shift (cm$^{-1}$)")
    beautify(ax)

    # d) Centroid shift
    ax = axs[1, 1]
    ax.axhline(0, lw=1.05, color=zero_line)
    ax.scatter(df["qm_freq"], df["shift_centroid"], s=24, color=blue, edgecolor="none")
    ax.set_xlim(args.xmin, args.xmax)
    ax.set_ylim(-80, 80)
    ax.set_xlabel(r"QM frequency (cm$^{-1}$)")
    ax.set_ylabel(r"Centroid shift (cm$^{-1}$)")
    beautify(ax)

    x = df["qm_freq"].to_numpy(float)
    y_peak = df["md_peak_freq"].to_numpy(float)
    y_cent = df["md_centroid"].to_numpy(float)
    lim_min = 0
    lim_max = max(np.nanmax(x), np.nanmax(y_peak), np.nanmax(y_cent)) + 150

    # e) Local peak correlation
    ax = axs[2, 0]
    ax.plot([lim_min, lim_max], [lim_min, lim_max], lw=1.0, color="black", alpha=0.75)
    ax.scatter(x, y_peak, s=24, color=blue, edgecolor="none")
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_xlabel(r"QM frequency (cm$^{-1}$)")
    ax.set_ylabel(r"MD local peak frequency (cm$^{-1}$)")
    beautify(ax)

    # f) Centroid correlation
    ax = axs[2, 1]
    ax.plot([lim_min, lim_max], [lim_min, lim_max], lw=1.0, color="black", alpha=0.75)
    ax.scatter(x, y_cent, s=24, color=blue, edgecolor="none")
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_xlabel(r"QM frequency (cm$^{-1}$)")
    ax.set_ylabel(r"MD centroid frequency (cm$^{-1}$)")
    beautify(ax)

    add_panel_labels(fig, axs.ravel(), ["a)", "b)", "c)", "d)", "e)", "f)"])

    root, ext = os.path.splitext(args.output)
    fig.savefig(args.output, dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    if args.png:
        fig.savefig(root + ".png", dpi=450)
    if args.pdf:
        fig.savefig(root + ".pdf")

    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
