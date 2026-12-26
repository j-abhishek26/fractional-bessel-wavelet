# Fractional Bessel–Hypergeometric Wavelets

> **Companion code, reproduced numerical outputs, and figures for:**
> *"Fractional Bessel–Hypergeometric Wavelets: Rigorous Construction, Spectral Theory, and Multi-Domain Applications"*
>
> Manuscript **MATCOM-D-26-03148** — *Mathematics and Computers in Simulation* (Elsevier)

---

## Authors

- **Linu Tess Antony** — Department of Basic Sciences, Amal Jyothi College of Engineering, Koovappally, Kanjirappally – 686 518, Kerala, India
- **S. N. Kumar** — Department of EEE, Amal Jyothi College of Engineering, Koovappally, Kanjirappally – 686 518, Kerala, India
- **J. Rajasingh** — Department of Mathematics, Kumaraguru College of Technology, Coimbatore – 641 049, Tamil Nadu, India
- **Abhishek J** — Department of AI&DS, Kumaraguru College of Technology, Coimbatore – 641 049, Tamil Nadu, India

---

## Overview

This repository provides the reproducible Python scripts, saved numerical outputs, generated LaTeX table fragments, and final figures for the one-parameter family of **fractional Bessel–hypergeometric kernels**:

$$\Psi_\nu(x) = x^\nu e^{-x}\,{}_2F_1\!\left(\nu+1,\;\nu+\tfrac{3}{2};\;2\nu+2;\,-x\right) = \frac{2^{2\nu+1}\,x^\nu e^{-x}}{\sqrt{1+x}\,\bigl(1+\sqrt{1+x}\bigr)^{2\nu+1}}, \qquad x \ge 0,\; \nu > -\tfrac{1}{2}.$$

The elementary quadratic-transformation identity (DLMF 15.8.13, Proposition 4.2) yields strict positivity $\Psi_\nu(x) > 0$ on $(0,\infty)$ and a $9.5\times$ evaluation speedup over generic `hyp2f1` calls (matching complex Morlet evaluation speed).

> **Note:** The earlier single-file script `bessel_wavelet_all_figures.py` from the initial commit has been removed and replaced by the modular, verified scripts in `code/` (it remains accessible in git history at commit `dea94dc`).

---

## Repository Structure

```text
.
├── code/
│   ├── ft_check.py                # Fourier transform quadrature & asymptotic 3F1 check (Table 3)
│   ├── caputo_verify.py           # Analytic Caputo derivative verification vs. Q & GL (Table 8)
│   ├── fde_collocation.py         # Genuine Caputo fractional BVP collocation solver (Fig. 8, Table 9)
│   ├── mri_experiment.py          # Real T1-weighted IXI MRI denoising benchmark (Section 6.2.3, Table 7)
│   ├── regenerate_figures.py      # Final figure generator + Parseval & cost checks (Figs. 1, 3–6, 9, 10; Tables 4, 6)
│   ├── ft_check_results.json      # Saved output from ft_check.py
│   ├── caputo_verify.json         # Saved output from caputo_verify.py
│   ├── fde_results.json           # Saved output from fde_collocation.py
│   ├── fde_singular.csv           # Error/conditioning data for u(t) = t^{1.5}(1-t)
│   ├── fde_smooth.csv             # Error/conditioning data for u(t) = sin^2(pi*t)
│   ├── fig_metrics.json           # Saved metrics from regenerate_figures.py
│   └── mri_out/                   # Saved IXI benchmark outputs (12 volumes, 77 test slices)
│       ├── mri_metadata.json
│       ├── mri_results.csv
│       ├── mri_summary.csv
│       ├── mri_table.tex          # Generated Table 7 LaTeX fragment
│       └── mri_wilcoxon.csv
├── figures/                       # Final high-resolution PNG figures (Figs. 1–10)
│   ├── fig1_time_freq.png
│   ├── fig2_3d_surface.png
│   ├── fig3_scalogram.png
│   ├── fig4_admissibility.png
│   ├── fig5_localization.png
│   ├── fig6_snr_comparison.png
│   ├── fig7_fde_convergence.png
│   ├── fig8_2d_filter.png
│   ├── fig9_seismic.png
│   └── fig10_power_quality.png
├── ft_check_table.tex             # Generated Table 3 LaTeX fragment
├── fde_rates.tex                  # Generated Table 9 LaTeX fragment
├── requirements.txt               # Verified Python dependencies
├── .gitignore
└── README.md
```

---

## Reproducibility & Environment

Tested with **Python 3.12** using:

```bash
git clone https://github.com/j-abhishek26/fractional-bessel-wavelet.git
cd fractional-bessel-wavelet
pip install -r requirements.txt
```

Run from the repository root:

```bash
# 1. Exact vs. quadrature vs. asymptotic 3F1 / withdrawn 3F2 Fourier checks (Table 3)
python code/ft_check.py

# 2. Analytic Caputo derivative verification (Table 8)
python code/caputo_verify.py

# 3. Genuine Caputo BVP collocation solver (writes fde_results.json used by Fig. 8, plus Table 9)
python code/fde_collocation.py

# 4. Regenerate Figs. 1, 3–6, 9, 10 and compute Tables 4 & 6 (Fig. 2 & Fig. 7 are unchanged)
python code/regenerate_figures.py

# 5. Real IXI T1-weighted MRI benchmark (streams 12 volumes from the public IXI archive)
python code/mri_experiment.py --download-ixi 12
```

*(Step 4 keeps existing `figures/fig2_3d_surface.png` and `figures/fig8_2d_filter.png` untouched. Step 5 requires network access to stream from the public IXI archive; see Data Attribution below.)*

---

## Figures (Manuscript Numbering)

| Paper Fig. | Filename | Script / Status | Description |
|------------|----------|-----------------|-------------|
| Fig. 1 | `figures/fig1_time_freq.png` | `regenerate_figures.py` | Time-domain profiles `Ψ_ν(x)` and exact angular-frequency spectrum `Ψ̂₂(ω)`, `ω ∈ [−20, 20]` |
| Fig. 2 | `figures/fig2_3d_surface.png` | Unchanged (`30 × 200` grid) | 3-D parameter surface `Ψ_ν(x)` over `(x, ν)`, flat linear facets |
| Fig. 3 | `figures/fig3_scalogram.png` | `regenerate_figures.py` | Chirp scalogram (5–120 Hz, `cos(2π(5+57.5t)t)`) with physical Hz and scale axes |
| Fig. 4 | `figures/fig4_admissibility.png` | `regenerate_figures.py` | Two-panel diagnostic: logarithmic divergence of `C_{Ψ_ν}(ω_min)` and strictly positive `Ψ̂_ν(0)` |
| Fig. 5 | `figures/fig5_localization.png` | `regenerate_figures.py` | Exact two-sided spreads `σ_t(ν)`, `σ_ω(ν)` and `σ_t σ_ω > 1/2` (`ν > 1/2`) |
| Fig. 6 | `figures/fig10_power_quality.png` | `regenerate_figures.py` | Power-quality disturbance scalogram (`Ψ₁`) with physical Hz and scale axes |
| Fig. 7 | `figures/fig8_2d_filter.png` | Unchanged (illustrative) | Synthetic concentric-ring 2-D isotropic filter bank illustration |
| Fig. 8 | `figures/fig7_fde_convergence.png` | `fde_collocation.py` + `regenerate_figures.py` | Genuine Caputo BVP convergence (`t^{1.5}(1−t)` and `sin²(πt)`) and condition number `κ₂(A_N)` |
| Fig. 9 | `figures/fig9_seismic.png` | `regenerate_figures.py` | Seismic facies decomposition (Ricker reflectors, `σ = 0.04`) with physical Hz and scale axes |
| Fig. 10 | `figures/fig6_snr_comparison.png` | `regenerate_figures.py` | 20-trial Monte Carlo normalised energy concentration ratio vs. SNR (`Ψ₂` vs. complex Morlet, `ω₀ = 6`) |

---

## Summary of Verified Results

| Result | Paper Reference | Key Verified Finding |
|--------|-----------------|----------------------|
| Elementary reduction | Proposition 4.2, Table 6 | Exact quadratic transformation (`6.5 × 10⁻²⁷` agreement vs. `hyp2f1`); `9.5×` speedup (`177.8` vs. `177.0 µs` Morlet) |
| Fourier transform & asymptotics | Lemma 4.6, Theorem 4.7, Table 3 | Exact rotated-contour integral matches quadrature to `10⁻¹⁶` (`ω ≤ 10`) and `10⁻⁹–10⁻¹³` (`ω ∈ [50, 200]`); withdrawn `₃F₂` errors `72.6%–635%` at `ω = 0` |
| `L²` membership & admissibility | Theorem 4.9, Remark 4.10, Fig. 4 | `Ψ_ν ∈ L¹ ∩ L²` for `ν > −1/2`; `Ψ̂_ν(0) > 0` (min `≈ 0.210` near `ν ≈ 3.02`); `C_{Ψ_ν} = ∞` logarithmically |
| Heisenberg uncertainty | Theorem 4.11, Remark 4.12, Fig. 5 | Two-sided `σ_t(ν) σ_ω(ν) > 1/2` for `ν > 1/2`, decreasing monotonically from `1.980` (`ν = 0.6`) to `0.575` (`ν = 8.0`) toward `1/2⁺` |
| Parseval verification | Table 4 | Exact discrete FFT Parseval residual `≤ 3.0 × 10⁻¹⁶` across all five canonical sets |
| Analytic Caputo derivative | Proposition 6.1, Table 8 | `K = 60` series agrees with 30-digit quadrature to `4.9 × 10⁻¹⁴–2.7 × 10⁻⁷` (`2.9–8.0 ms` vs. `1.44–6.88 s`) |
| Caputo BVP collocation | Section 6.3.4, Fig. 8, Table 9 | Algebraic rate `p = 1.93 ± 0.02` (`κ₂ = 9.46 × 10³`, `34×` lower than Legendre) on `t^{1.5}(1−t)`; Legendre stays spectral on `sin²(πt)` |
| Real-MRI denoising benchmark | Section 6.2.3, Table 7 | Highest WM–GM CNR at `σ = 3%` (`3.426 ± 0.458`); trails BM3D, NLM, anisotropic diffusion, `sym8`, `db4`, and classical Bessel on PSNR/SSIM/SNR/EPI/Dice (`p < 10⁻³`) |
| SNR energy concentration | Section 6.5, Fig. 10 | Comparable at `−5 dB` (`0.656` vs. `0.647`); complex Morlet leads at `0–20 dB` (`0.811–0.958` vs. `0.688–0.715`) |

---

## Data Attribution

Real T1-weighted structural brain MRI volumes used in `code/mri_experiment.py` are not redistributed here. They come from the open **IXI dataset** (Imperial College London; Hammersmith Hospital and Guy's Hospital), released under **CC BY-SA 3.0**:
- Portal: http://brain-development.org/ixi-dataset/
- Archive: https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar

The benchmark uses the first 12 streamed volumes (`IXI002`, `IXI012`–`IXI017`, `IXI019`–`IXI023`; 2 tuning subjects, 10 test subjects, 77 axial slices).
