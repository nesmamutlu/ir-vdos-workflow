import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d


def detect_columns(df):
    freq_col = [c for c in df.columns if any(k in c.lower() for k in ["freq", "wave", "cm"])]
    int_col = [
        c for c in df.columns
        if any(k in c.lower() for k in ["int", "dos", "abs", "trans"])
    ]

    if not freq_col:
        raise ValueError(f"Could not detect frequency column in: {df.columns.tolist()}")

    if not int_col:
        raise ValueError(f"Could not detect intensity column in: {df.columns.tolist()}")

    return freq_col[0], int_col[0]


def load_and_process(csv_file, smooth_sigma=1, invert=False):
    df = pd.read_csv(csv_file)

    freq_col, int_col = detect_columns(df)

    x = df[freq_col].values
    y = df[int_col].values

    # keep only physical IR region
    mask = (x >= 500) & (x <= 4000)
    x = x[mask]
    y = y[mask]

    # experimental transmittance inversion
    if invert:
        y = np.max(y) - y

    # smoothing
    y = gaussian_filter1d(y, sigma=smooth_sigma)

    # normalization
    y = y / np.max(np.abs(y))

    print(f"Loaded {csv_file}")
    print(f"  frequency column: {freq_col}")
    print(f"  intensity column: {int_col}")
    print(f"  plotted range: {x.min():.2f}-{x.max():.2f} cm^-1")

    return x, y


parser = argparse.ArgumentParser(description="Plot VDOS / IR comparison")

parser.add_argument("--harmonic", required=True, help="QM harmonic spectrum CSV")
parser.add_argument("--experiment", required=True, help="Experimental IR CSV")
parser.add_argument("--nequip", required=True, help="NequIP VDOS CSV")

parser.add_argument("--ani", default=None, help="ANI-2x VDOS CSV")
parser.add_argument("--gaff2", default=None, help="GAFF2 VDOS CSV")

parser.add_argument(
    "--harmonic-scale",
    type=float,
    default=1.0,
    help="Scaling factor for harmonic frequencies"
)

parser.add_argument(
    "--invert-experiment",
    action="store_true",
    help="Invert experimental spectrum (for transmittance data)"
)

parser.add_argument("--output", default="vdos_comparison.png", help="Output figure name")

args = parser.parse_args()

spectra = []

# experiment
x_exp, y_exp = load_and_process(
    args.experiment,
    invert=args.invert_experiment
)
spectra.append(("Experiment", x_exp, y_exp, "#2ca25f"))

# harmonic
x_h, y_h = load_and_process(args.harmonic)
x_h = x_h * args.harmonic_scale
spectra.append(("Harmonic QM", x_h, y_h, "#f28e2b"))

# nequip
x_n, y_n = load_and_process(args.nequip)
spectra.append(("NequIP", x_n, y_n, "#ef3b2c"))

# optional ANI
if args.ani:
    x_a, y_a = load_and_process(args.ani)
    spectra.append(("ANI-2x", x_a, y_a, "blue"))

# optional GAFF2
if args.gaff2:
    x_g, y_g = load_and_process(args.gaff2)
    spectra.append(("GAFF2", x_g, y_g, "orange"))

plt.figure(figsize=(8, 5))

offset = 1.25

for i, (label, x, y, color) in enumerate(spectra):
    plt.plot(x, y + i * offset, lw=1.5, color=color, label=label)

plt.xlim(500, 4000)
plt.xlabel(r"Frequency (cm$^{-1}$)", fontsize=12)
plt.ylabel("Normalized intensity", fontsize=12)
plt.legend(frameon=False)
plt.tight_layout()

plt.savefig(args.output, dpi=600)
plt.show()

print(f"\nSaved figure: {args.output}")
