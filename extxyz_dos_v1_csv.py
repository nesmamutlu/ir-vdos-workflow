import numpy as np
from ase.io import read
import argparse
import os
import pandas as pd
from scipy.fft import rfft, rfftfreq

parser = argparse.ArgumentParser()
parser.add_argument("extxyz")
parser.add_argument("--begin", "-b", type=int, default=0)
parser.add_argument("--end", "-e", type=int, default=None)
parser.add_argument("--dt", type=float, default=1.0)  # fs
args = parser.parse_args()

# -------------------
# READ TRAJECTORY
# -------------------
images = read(args.extxyz, index=":")[args.begin:args.end]
nsteps = len(images)
natoms = len(images[0])

dt = args.dt  # fs

# -------------------
# VELOCITY FROM POSITIONS
# -------------------
velocities = np.zeros((nsteps - 1, natoms, 3))

for t in range(nsteps - 1):
    r1 = images[t].get_positions()
    r2 = images[t + 1].get_positions()
    velocities[t] = (r2 - r1) / dt

# -------------------
# FLATTEN
# -------------------
vel_flat = velocities.reshape(nsteps - 1, -1)
vel_flat -= np.mean(vel_flat, axis=0)

# -------------------
# VACF
# -------------------
vacf = np.zeros(nsteps - 1)

for i in range(vel_flat.shape[1]):
    vacf += np.correlate(vel_flat[:, i], vel_flat[:, i], mode="full")[nsteps-2:]

vacf /= vel_flat.shape[1]
vacf /= np.arange(nsteps - 1, 0, -1)

# -------------------
# FFT → VDOS
# -------------------
dt_ps = dt * 1e-3
freq = rfftfreq(nsteps - 1, dt_ps)
vdos = np.abs(rfft(vacf))

freq_cm1 = freq * 33.356

# -------------------
# CSV OUTPUT
# -------------------
base = os.path.splitext(os.path.basename(args.extxyz))[0]
csv_file = f"vdos_{base}.csv"

df = pd.DataFrame({
    "frequency_cm1": freq_cm1,
    "vdos": vdos
})

df.to_csv(csv_file, index=False)

print(f"✅ CSV saved: {csv_file}")
