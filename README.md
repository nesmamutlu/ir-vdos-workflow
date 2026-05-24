# IR, VDOS, and QM-Guided Vibrational Analysis Workflow

This repository contains a complete workflow for:

1. Extracting harmonic vibrational frequencies and IR intensities from Gaussian calculations
2. Generating broadened harmonic IR spectra
3. Computing NequIP-MD vibrational density of states (VDOS) spectra
4. Comparing harmonic, VDOS, and experimental IR spectra
5. Performing QM-guided MD vibrational mode assignments
6. Generating publication-style six-panel comparison figures

---

# Repository Structure

```text
ir-vdos-workflow/
├── README.md
├── ir_extract.py
├── extxyz_dos_v1_csv.py
├── plot_vdos_cli_scaled.py
├── compare_qm_vdos_qmguided.py
├── plot_vdos_six_panel_general.py
└── examples/

1. Generate Harmonic QM IR Spectrum
python ../5961/ir_extract.py \
    ../../harmonic/heavy_10_freq/5826_freq.log \
    --method lorentzian \
    --broadening 10 \
    --xmin 0 \
    --xmax 20000

2. Generate NequIP-MD VDOS Spectrum
python ../5826/extxyz_dos_v1_csv.py \
    -b 500 \
    -e 4000 \
    303500_Estradiol_diacetate_0bar_300K.extxyz

3. Compare Harmonic, VDOS, and Experimental IR Spectra
python plot_vdos_cli_scaled.py \
    --harmonic lorentzian_spectrum.csv \
    --nequip vdos_5826_Amphetamine_0bar_300K.csv \
    --experiment 5826_Amphetamine_300-62-9-IR_experiment_ir.csv \
    --harmonic-scale 1
Optional Experimental Spectrum Inversion
--invert-experiment

4. QM-Guided MD Vibrational Assignment
python compare_qm_vdos_qmguided.py \
    --qm vibrational_modes.csv \
    --vdos vdos_5826_Amphetamine_0bar_300K.csv \
    --scale 1.0 \
    --smooth gaussian \
    --smooth-sigma 2 \
    --window midpoint_capped \
    --max-half-window 100 \
    --min-freq 50 \
    --max-freq 4000 \
    --out-prefix 5826_lig1

5. Generate Final Six-Panel Publication Figure
python plot_vdos_six_panel_general.py \
    --experiment experiment_ir.csv \
    --harmonic lorentzian_spectrum.csv \
    --nequip vdos.csv \
    --per-mode per_mode.csv \
    --vdos-used vdos_used.csv \
    --modes vibrational_modes.csv \
    --output final_figure.tiff \
    --png \
    --pdf

Optional Arguments
Molecule annotation
--molecule-name "L-Glutamine" \
--molecule-formula 'C$_5$H$_{10}$N$_2$O$_3$'

python plot_vdos_six_panel_general.py \
    --experiment 5826_L_Glutamine_experiment.csv \
    --harmonic lorentzian_spectrum.csv \
    --nequip vdos_5826_L_Glutamine.csv \
    --per-mode 5826_per_mode.csv \
    --vdos-used 5826_vdos_used.csv \
    --modes vibrational_modes.csv \
    --molecule-name "L-Glutamine" \
    --molecule-formula 'C$_5$H$_{10}$N$_2$O$_3$' \
    --invert-experiment \
    --output L_Glutamine_final.tiff \
    --png \
    --pdf
