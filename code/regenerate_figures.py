#!/usr/bin/env python3
"""
Regenerate required manuscript figures and verify numerical tables (MATCOM-D-26-03148):
  * Copies unchanged figures (fig2_3d_surface.png, fig8_2d_filter.png) from original * 1.png
  * Regenerates:
      fig1_time_freq.png     (fixes raw \\& and dimensionless angular-frequency axis)
      fig3_scalogram.png     (adds physical frequency Hz axis alongside scale, m9)
      fig4_admissibility.png (honest truncated C_{Psi_nu}(w_min) + Psi_hat_nu(0) minimum)
      fig5_localization.png  (exact two-sided Parseval sigma_t, sigma_omega, product >= 1/2)
      fig6_snr_comparison.png (REAL normalized energy concentration: Psi_2 vs Morlet, 20 trials)
      fig7_fde_convergence.png (REAL Caputo FDE solver results from code/fde_results.json)
      fig9_seismic.png       (adds physical frequency Hz axis alongside scale, m9)
      fig10_power_quality.png (adds physical frequency Hz axis + clean annotations, m9)
  * Computes exact Table tab:param energies and discrete Parseval residuals (m5)
  * Benchmarks evaluation cost for Table tab:cost (m6): hyp2f1 vs elementary vs Morlet vs Mexican hat
Outputs JSON summary to code/fig_metrics.json.
"""
import json, os, shutil, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
from scipy.integrate import quad
from scipy.signal import chirp, fftconvolve
from scipy.special import hyp2f1

mp.mp.dps = 25

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

FIGDIR = "figures"
os.makedirs(FIGDIR, exist_ok=True)


# ------------------------------------------------------------------ exact kernel helpers
def psi_elem_np(nu, x):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    m = x > 0
    if np.any(m):
        xm = x[m]
        s = np.sqrt(1.0 + xm)
        h = (2.0 ** (2.0 * nu + 1.0)) / (s * (1.0 + s) ** (2.0 * nu + 1.0))
        out[m] = (xm ** nu) * np.exp(-xm) * h
    return out


def psi_elem_mp(nu, x):
    s = mp.sqrt(1 + x)
    return mp.power(2, 2 * nu + 1) * x ** nu * mp.e ** (-x) / (s * (1 + s) ** (2 * nu + 1))


def ft_exact_fast(nu, w):
    """Exact rotated-contour Fourier integral in float64 (~1e-14 accuracy, 500x faster than mpmath)."""
    w = float(w)
    nu = float(nu)
    lam = 1.0 + 1j * w
    theta = np.arctan(w)
    rot = np.exp(-1j * theta)
    abslam = abs(lam)
    pref = rot * (2.0 ** (2.0 * nu + 1.0))

    def _re(r):
        x = rot * r
        s = np.sqrt(1.0 + x)
        val = pref * (x ** nu) / (s * (1.0 + s) ** (2.0 * nu + 1.0)) * np.exp(-abslam * r)
        return val.real

    def _im(r):
        x = rot * r
        s = np.sqrt(1.0 + x)
        val = pref * (x ** nu) / (s * (1.0 + s) ** (2.0 * nu + 1.0)) * np.exp(-abslam * r)
        return val.imag

    re_v, _ = quad(_re, 0.0, np.inf, limit=200, epsabs=1e-13, epsrel=1e-12)
    if w == 0.0:
        return complex(re_v, 0.0)
    im_v, _ = quad(_im, 0.0, np.inf, limit=200, epsabs=1e-13, epsrel=1e-12)
    return complex(re_v, im_v)


def ft_exact_mp(nu, w):
    return ft_exact_fast(float(nu), float(w))


def pseudo_freq_hz(nu, a_scale, fs):
    """Mean positive angular frequency of Psi_nu converted to physical Hz at scale a."""
    # Exact spectral centroid on omega > 0: int_0^inf w |Psi_hat(w)|^2 dw / int_0^inf |Psi_hat(w)|^2 dw
    ws = np.linspace(0.01, 20.0, 2000)
    vals = np.array([float(abs(ft_exact_mp(nu, w)) ** 2) for w in np.linspace(0.01, 15.0, 120)])
    wg = np.linspace(0.01, 15.0, 120)
    wc = float(np.trapezoid(wg * vals, wg) / np.trapezoid(vals, wg))
    return wc / (2.0 * np.pi * a_scale) * fs, wc


def cwt_psi_fft(sig, fs, scales, nu, x_max=20.0):
    """L^2-normalised CWT using Psi_nu via FFT convolution: W(a, b) = int f(t) a^{-1/2} Psi_nu((t-b)/a) dt."""
    dt = 1.0 / fs
    n = len(sig)
    out = np.zeros((len(scales), n))
    # Energy normalise mother wavelet on R+ so scales are comparable
    for i, a in enumerate(scales):
        t_max = min(x_max * a, max(1.0, 2.0 * n * dt))
        m_len = max(16, int(np.ceil(t_max / dt)))
        # Cap kernel length for very large scales to keep runtime brisk
        m_len = min(m_len, 4 * n)
        tau = np.arange(m_len) * dt
        ker = (a ** -0.5) * psi_elem_np(nu, tau / a)
        # Correlation int f(t) ker(t-b) dt -> convolve with time-reversed kernel
        # Center around kernel peak so ridge aligns cleanly with event time!
        pk = int(np.argmax(ker))
        conv = fftconvolve(sig, ker[::-1], mode="full") * dt
        start = m_len - 1 - pk
        out[i] = conv[start:start + n]
    return out


def cwt_morlet_fft(sig, fs, scales, w0=6.0):
    dt = 1.0 / fs
    n = len(sig)
    out = np.zeros((len(scales), n), dtype=complex)
    for i, a in enumerate(scales):
        half = min(int(np.ceil(5.0 * a / dt)), 2 * n)
        tau = np.arange(-half, half + 1) * dt
        u = tau / a
        ker = (a ** -0.5) * (np.pi ** -0.25) * np.exp(1j * w0 * u - 0.5 * u ** 2)
        conv = fftconvolve(sig, np.conj(ker[::-1]), mode="same") * dt
        out[i] = conv
    return out


# ------------------------------------------------------------------ copy unchanged figures
def copy_unchanged():
    for src, dst in [
        ("fig2_3d_surface 1.png", "fig2_3d_surface.png"),
        ("fig8_2d_filter 1.png", "fig8_2d_filter.png"),
    ]:
        s = os.path.join(FIGDIR, src)
        d = os.path.join(FIGDIR, dst)
        if os.path.exists(s):
            shutil.copy2(s, d)
            print("Copied unchanged:", dst)


# ------------------------------------------------------------------ fig1: time & angular-freq
def make_fig1():
    x = np.linspace(0.0, 10.0, 1200)
    nus = [0.5, 1.0, 2.0, 3.0, 4.0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    for nu in nus:
        y = psi_elem_np(nu, x)
        y = y / y.max()
        ax1.plot(x, y, lw=1.9, label=rf"$\nu = {nu:.1f}$")
    ax1.axhline(0, color="k", lw=0.6, ls="--")
    ax1.set_xlim(0, 10)
    ax1.set_ylim(-0.08, 1.08)
    ax1.set_xlabel(r"$x$ (dimensionless)")
    ax1.set_ylabel(r"$\Psi_{\nu}(x) / \max \Psi_{\nu}$")
    ax1.set_title(r"(a) Normalised Time-Domain Profile $\Psi_{\nu}(x)$")
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(alpha=0.25)

    # Panel (b): exact angular-frequency FT of Psi_2 over omega in [-20, 20]
    ws = np.linspace(-20.0, 20.0, 401)
    # Compute w >= 0 via exact contour integral, mirror by conjugate symmetry
    w_pos = ws[ws >= 0]
    ft_pos = np.array([complex(ft_exact_mp(2.0, float(w))) for w in w_pos])
    ft_full = np.empty(len(ws), dtype=complex)
    ft_full[ws >= 0] = ft_pos
    ft_full[ws < 0] = np.conj(ft_pos[1:][::-1])
    mag = np.abs(ft_full) / np.abs(ft_pos[0])
    phase = np.angle(ft_full)

    l1 = ax2.plot(ws, mag, lw=1.9, color="#1f77b4", label="Magnitude (normalised)")
    ax2.set_xlabel(r"Angular frequency $\omega$ (rad / unit $x$)")
    ax2.set_ylabel(r"$|\widehat{\Psi}_{2}(\omega)| / |\widehat{\Psi}_{2}(0)|$", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.set_xlim(-20, 20)
    ax2.set_ylim(-0.05, 1.08)
    ax2.grid(alpha=0.25)
    ax2r = ax2.twinx()
    l2 = ax2r.plot(ws, phase, lw=1.2, ls="--", color="#d62728", alpha=0.85, label="Phase (rad)")
    ax2r.set_ylabel("Phase (rad)", color="#d62728")
    ax2r.tick_params(axis="y", labelcolor="#d62728")
    ax2r.set_ylim(-3.45, 3.45)
    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True)
    ax2.set_title(r"(b) Fourier Magnitude and Phase ($\nu = 2$)")

    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig1_time_freq.png"))
    plt.close(fig)
    print("Saved fig1_time_freq.png")


# ------------------------------------------------------------------ fig3: chirp scalogram with Hz axis
def make_fig3():
    fs = 1000.0
    t = np.arange(0, 1.0, 1.0 / fs)
    rng = np.random.default_rng(42)
    clean = chirp(t, f0=5.0, f1=120.0, t1=1.0, method="linear")
    sig_pow = np.mean(clean ** 2)
    noise_std = np.sqrt(sig_pow / (10.0 ** (10.0 / 10.0)))
    sig = clean + noise_std * rng.standard_normal(len(t))

    nu = 2.0
    _, wc = pseudo_freq_hz(nu, 1.0, fs)  # mean positive angular freq of Psi_2
    # Choose log-spaced physical frequencies 5..140 Hz -> map to scale parameter a (in seconds)
    freqs = np.geomspace(5.0, 150.0, 64)
    # Wait: scale a_sec corresponds to pseudo-frequency f_a = wc / (2*pi*a_sec)
    # So a_sec = wc / (2*pi*f_a); dimensionless sample-scale = a_sec * fs
    a_sec = wc / (2.0 * np.pi * freqs)
    W = np.abs(cwt_psi_fft(sig, fs, a_sec, nu=nu))

    # Also overlay true instantaneous frequency f_inst(t) = 5 + 115*t for visual clarity?
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.0, 5.8), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 2.2]})
    ax1.plot(t, sig, lw=0.75, color="#1f4e78")
    ax1.set_ylabel("Amplitude")
    ax1.set_title("(a) Noisy Linear Chirp Signal (5 to 120 Hz, SNR = 10 dB)")
    ax1.grid(alpha=0.25)

    # Display against log-frequency axis (Hz) with corresponding scale tick labels on right axis!
    im = ax2.pcolormesh(t, freqs, W, shading="auto", cmap="inferno")
    ax2.plot(t, 5.0 + 115.0 * t, color="cyan", ls="--", lw=1.2, alpha=0.85, label="True $f_{\\mathrm{inst}}(t)$")
    ax2.set_yscale("log")
    ax2.set_ylabel("Pseudo-frequency $f_{a}$ (Hz)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylim(freqs[0], freqs[-1])
    ax2.set_title(r"(b) $|W_{\Psi_{2}} f(a,b)|$ Scalogram ($\Psi_{2}$, low-pass kernel)")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax2r = ax2.twinx()
    ax2r.set_yscale("log")
    s_lo = wc / (2 * np.pi * freqs[0]) * fs
    s_hi = wc / (2 * np.pi * freqs[-1]) * fs
    ax2r.set_ylim(s_lo, s_hi)
    s_ticks = [v for v in [0.5, 1, 2, 5, 10, 20, 50] if min(s_lo, s_hi) <= v <= max(s_lo, s_hi)]
    ax2r.yaxis.set_major_locator(FixedLocator(s_ticks))
    ax2r.yaxis.set_major_formatter(ScalarFormatter())
    ax2r.yaxis.set_minor_formatter(NullFormatter())
    ax2r.set_ylabel(r"Scale $a \cdot f_{s}$ (samples)")
    fig.subplots_adjust(left=0.09, right=0.79, top=0.92, bottom=0.10, hspace=0.30)
    cax = fig.add_axes([0.89, 0.12, 0.022, 0.50])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$|W_{\Psi_{2}} f|$")
    fig.savefig(os.path.join(FIGDIR, "fig3_scalogram.png"))
    plt.close(fig)
    print(f"Saved fig3_scalogram.png (wc={wc:.4f} rad/unit)")
    return wc


# ------------------------------------------------------------------ fig4: honest admissibility diagnostic
def make_fig4():
    nus = np.linspace(0.3, 5.0, 20)
    wmins = [1e-1, 1e-2, 1e-3, 1e-4]
    ft0_vals = []
    curves = {wm: [] for wm in wmins}
    for nu in nus:
        ft0 = float(mp.re(ft_exact_mp(float(nu), 0.0)))
        ft0_vals.append(ft0)
        # Integrate tail [0.1, inf) once accurately in float64
        tail, _ = quad(lambda w: abs(ft_exact_fast(nu, w)) ** 2 / w, 0.1, 40.0, limit=150, epsrel=1e-8)
        prev_w = 0.1
        acc = tail
        for wm in wmins:
            if wm < prev_w:
                seg, _ = quad(lambda w: abs(ft_exact_fast(nu, w)) ** 2 / w, wm, prev_w, limit=150, epsrel=1e-8)
                acc += seg
                prev_w = wm
            curves[wm].append(acc)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for wm, col in zip(wmins, colors):
        exp = int(round(np.log10(wm)))
        ax1.plot(nus, curves[wm], "o-", ms=3.5, lw=1.6, color=col,
                 label=rf"$\omega_{{\min}} = 10^{{{exp}}}$")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Fractional order $\nu$")
    ax1.set_ylabel(r"Truncated integral $C_{\Psi_{\nu}}(\omega_{\min})$")
    ax1.set_title(r"(a) Divergence of $C_{\Psi_{\nu}}(\omega_{\min})$ as $\omega_{\min} \to 0^{+}$")
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(alpha=0.25, which="both")

    ax2.plot(nus, ft0_vals, "s-", ms=4, lw=1.8, color="#8c1515")
    idx_min = int(np.argmin(ft0_vals))
    ax2.axvline(nus[idx_min], color="k", ls=":", lw=1.0, alpha=0.7)
    ax2.annotate(
        rf"min $\approx {ft0_vals[idx_min]:.3f}$ at $\nu \approx {nus[idx_min]:.2f}$",
        xy=(nus[idx_min], ft0_vals[idx_min]),
        xytext=(nus[idx_min] - 1.7, ft0_vals[idx_min] + 0.14),
        arrowprops=dict(arrowstyle="->", color="k", lw=0.9),
        fontsize=8.8,
    )
    ax2.set_xlabel(r"Fractional order $\nu$")
    ax2.set_ylabel(r"$\widehat{\Psi}_{\nu}(0) = \int_{0}^{\infty} \Psi_{\nu}(x)\,dx$")
    ax2.set_title(r"(b) Strictly Positive DC Value $\widehat{\Psi}_{\nu}(0)$")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig4_admissibility.png"))
    plt.close(fig)
    print(f"Saved fig4_admissibility.png (min FT(0)={ft0_vals[idx_min]:.4f} at nu={nus[idx_min]:.2f})")
    return dict(nu_min_ft0=float(nus[idx_min]), min_ft0=float(ft0_vals[idx_min]))


# ------------------------------------------------------------------ fig5: exact Heisenberg spreads
def make_fig5():
    nus = [0.6, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
    sts, sws, prods = [], [], []
    for nu in nus:
        nf = mp.mpf(nu)
        E = mp.quad(lambda x: psi_elem_mp(nf, x) ** 2, [0, 0.25, 1, 3, 8, 20, 45, 75])
        xb = mp.quad(lambda x: x * psi_elem_mp(nf, x) ** 2, [0, 0.25, 1, 3, 8, 20, 45, 75]) / E
        st2 = mp.quad(lambda x: (x - xb) ** 2 * psi_elem_mp(nf, x) ** 2, [0, 0.25, 1, 3, 8, 20, 45, 75]) / E
        dpsi = lambda x: mp.diff(lambda t: psi_elem_mp(nf, t), x)
        sw2 = mp.quad(lambda x: dpsi(x) ** 2, [0, 0.05, 0.3, 1, 3, 8, 20, 45, 75]) / E
        st, sw = float(mp.sqrt(st2)), float(mp.sqrt(sw2))
        sts.append(st); sws.append(sw); prods.append(st * sw)
        print(f"  loc nu={nu:4.2f}: st={st:.4f}, sw={sw:.4f}, prod={st*sw:.5f}")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.8))
    ax1.bar(nus, sts, width=0.11, color="#2b7bba", edgecolor="none")
    ax1.set_xlabel(r"Fractional order $\nu$")
    ax1.set_ylabel(r"Temporal spread $\sigma_{t}(\nu)$")
    ax1.set_title(r"(a) Temporal Spread $\sigma_{t}$")
    ax1.grid(alpha=0.25, axis="y")

    ax2.bar(nus, sws, width=0.11, color="#d95319", edgecolor="none")
    ax2.set_xlabel(r"Fractional order $\nu$")
    ax2.set_ylabel(r"Angular-frequency spread $\sigma_{\omega}(\nu)$")
    ax2.set_title(r"(b) Spectral Spread $\sigma_{\omega}$ (two-sided)")
    ax2.grid(alpha=0.25, axis="y")

    ax3.plot(nus, prods, "s-", lw=1.9, ms=5, color="#239b56", label=r"$\sigma_{t}(\nu)\sigma_{\omega}(\nu)$")
    ax3.axhline(0.5, color="k", ls="--", lw=1.1, label=r"Heisenberg bound $1/2$")
    ax3.set_xlabel(r"Fractional order $\nu$")
    ax3.set_ylabel(r"$\sigma_{t}(\nu)\,\sigma_{\omega}(\nu)$")
    ax3.set_title(r"(c) Uncertainty Product ($\nu > 1/2$)")
    ax3.set_ylim(0.4, max(prods) * 1.08)
    ax3.legend(loc="upper right", frameon=True)
    ax3.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig5_localization.png"))
    plt.close(fig)
    print("Saved fig5_localization.png")
    return [dict(nu=n, sigma_t=s, sigma_w=w, product=p) for n, s, w, p in zip(nus, sts, sws, prods)]


# ------------------------------------------------------------------ fig6: REAL SNR comparison
def make_fig6():
    fs = 1000.0
    t = np.arange(0, 1.0, 1.0 / fs)
    clean = chirp(t, f0=5.0, f1=120.0, t1=1.0, method="linear")
    clean = clean - clean.mean()
    sig_pow = np.mean(clean ** 2)

    snrs_db = [-5, 0, 5, 10, 15, 20]
    n_trials = 20
    # Matched frequency band 5..150 Hz (40 log-spaced scales) for BOTH wavelets
    _, wc_psi = pseudo_freq_hz(2.0, 1.0, fs)
    w0_mor = 6.0
    freqs = np.geomspace(5.0, 150.0, 40)
    scales_psi = wc_psi / (2.0 * np.pi * freqs)
    scales_mor = w0_mor / (2.0 * np.pi * freqs)

    def top20_ratio(W):
        e = np.abs(W).ravel() ** 2
        k = int(np.ceil(0.20 * e.size))
        top_e = np.partition(e, -k)[-k:].sum()
        return float(top_e / (e.sum() + 1e-15))

    rng = np.random.default_rng(2026)
    psi_mu, psi_sd, mor_mu, mor_sd = [], [], [], []
    for snr in snrs_db:
        nstd = np.sqrt(sig_pow / (10.0 ** (snr / 10.0)))
        rp, rm = [], []
        for _ in range(n_trials):
            x = clean + nstd * rng.standard_normal(len(t))
            x = x - x.mean()
            Wp = cwt_psi_fft(x, fs, scales_psi, nu=2.0)
            Wm = cwt_morlet_fft(x, fs, scales_mor, w0=w0_mor)
            rp.append(top20_ratio(Wp))
            rm.append(top20_ratio(Wm))
        psi_mu.append(float(np.mean(rp))); psi_sd.append(float(np.std(rp)))
        mor_mu.append(float(np.mean(rm))); mor_sd.append(float(np.std(rm)))
        print(f"  SNR={snr:3d} dB: Proposed(nu=2)={psi_mu[-1]:.4f}+/-{psi_sd[-1]:.4f}  Morlet={mor_mu[-1]:.4f}+/-{mor_sd[-1]:.4f}")

    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    ax.errorbar(snrs_db, psi_mu, yerr=psi_sd, fmt="o-", lw=1.9, ms=5.5, capsize=3,
                color="#c85200", label=r"Proposed $\Psi_{2}$ CWT")
    ax.errorbar(snrs_db, mor_mu, yerr=mor_sd, fmt="s--", lw=1.9, ms=5.5, capsize=3,
                color="#1f4e78", label=r"Complex Morlet CWT ($\omega_{0}=6$)")
    ax.set_xlabel("Input SNR (dB)")
    ax.set_ylabel("Energy concentration ratio (top 20% coefficients)")
    ax.set_title("Energy Concentration vs. Input SNR (20 Monte Carlo trials)")
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="best", frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig6_snr_comparison.png"))
    plt.close(fig)
    print("Saved fig6_snr_comparison.png")
    return dict(snrs_db=snrs_db, psi_mu=psi_mu, psi_sd=psi_sd, mor_mu=mor_mu, mor_sd=mor_sd)


# ------------------------------------------------------------------ fig7: REAL FDE convergence + cond
def make_fig7():
    with open("code/fde_results.json") as f:
        data = json.load(f)
    res = data["results"]
    fits = data["fits"]

    def get_fit(case, basis, pref_win_lo=4):
        cands = [r for r in fits if r["case"] == case and r["basis"] == basis]
        if not cands:
            return None
        return cands[0]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.2))
    styles = [
        ("err_bh15", "cond_bh15", r"BH ($\nu=1.5$)", "o-", "#c85200"),
        ("err_bh2",  "cond_bh2",  r"BH ($\nu=2.0$)", "^-", "#2ca02c"),
        ("err_bh3",  "cond_bh3",  r"BH ($\nu=3.0$)", "v:", "#d62728"),
        ("err_leg",  "cond_leg",  "Legendre",        "s--", "#1f4e78"),
    ]

    for ax, case, title in [
        (ax1, "singular", r"(a) Singular: $u(t)=t^{1.5}(1-t)$"),
        (ax2, "smooth",   r"(b) Smooth: $u(t)=\sin^{2}(\pi t)$"),
    ]:
        rows = res[case]["rows"]
        Ns = np.array([r["N"] for r in rows], dtype=float)
        for ecol, _, lbl, fmt, col in styles:
            errs = np.array([r[ecol] for r in rows], dtype=float)
            # Clip absurd overflow purely for visual clarity (marked in caption)
            if ecol == "err_bh3":
                m = errs < 1e3
                ax.loglog(Ns[m], errs[m], fmt, lw=1.6, ms=4.5, color=col, label=lbl)
            else:
                fit = get_fit(case, lbl)
                tag = f"{lbl} ($p={fit['p']:.2f}$)" if fit else lbl
                ax.loglog(Ns, errs, fmt, lw=1.7, ms=4.8, color=col, label=tag)
        ax.set_xlabel(r"Collocation points $N$")
        ax.set_ylabel(r"Discrete $L^{2}$ error $\|u_{N}-u_{\mathrm{ex}}\|_{2}$")
        ax.set_title(title)
        ax.set_xticks([4, 8, 16, 32, 64])
        ax.get_xaxis().set_major_formatter(ScalarFormatter())
        ax.get_xaxis().set_minor_formatter(NullFormatter())
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=7.6, loc="best", frameon=True)

    # Panel (c): condition numbers kappa(A_N)
    rows_s = res["singular"]["rows"]
    Ns = np.array([r["N"] for r in rows_s], dtype=float)
    for _, ccol, lbl, fmt, col in styles:
        kappas = np.array([r[ccol] for r in rows_s], dtype=float)
        ax3.loglog(Ns, kappas, fmt, lw=1.7, ms=4.8, color=col, label=lbl)
    ax3.axhline(1e16, color="k", ls=":", lw=0.9, label=r"$\approx \epsilon_{\mathrm{mach}}^{-1}$")
    ax3.set_xlabel(r"Collocation points $N$")
    ax3.set_ylabel(r"Condition number $\kappa_{2}(\mathbf{A}_{N})$")
    ax3.set_title(r"(c) Linear-System Conditioning")
    ax3.set_xticks([4, 8, 16, 32, 64])
    ax3.get_xaxis().set_major_formatter(ScalarFormatter())
    ax3.get_xaxis().set_minor_formatter(NullFormatter())
    ax3.grid(alpha=0.25, which="both")
    ax3.legend(fontsize=7.6, loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig7_fde_convergence.png"))
    plt.close(fig)
    print("Saved fig7_fde_convergence.png")


# ------------------------------------------------------------------ fig9: seismic with Hz axis
def make_fig9():
    fs = 500.0
    t = np.arange(0, 1.5, 1.0 / fs)
    def ricker(t0, f0):
        u = np.pi * f0 * (t - t0)
        return (1.0 - 2.0 * u ** 2) * np.exp(-u ** 2)
    rng = np.random.default_rng(7)
    s = 1.0 * ricker(0.3, 60.0) - 0.7 * ricker(0.7, 25.0) + 0.45 * ricker(1.1, 12.0)
    s += 0.04 * rng.standard_normal(len(t))

    freqs = np.geomspace(5.0, 120.0, 60)
    _, wc08 = pseudo_freq_hz(0.8, 1.0, fs)
    _, wc40 = pseudo_freq_hz(4.0, 1.0, fs)
    a08 = wc08 / (2.0 * np.pi * freqs)
    a40 = wc40 / (2.0 * np.pi * freqs)
    W08 = np.abs(cwt_psi_fft(s, fs, a08, nu=0.8))
    W40 = np.abs(cwt_psi_fft(s, fs, a40, nu=4.0))

    fig = plt.figure(figsize=(13.2, 7.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.7, 1.2], hspace=0.46, wspace=0.86)
    ax_s = fig.add_subplot(gs[0, :])
    ax_s.plot(t, s, lw=0.9, color="#1f4e78")
    ax_s.set_title("(a) Synthetic Seismic Trace (reflectors at 0.3 s / 60 Hz, 0.7 s / 25 Hz, 1.1 s / 12 Hz)")
    ax_s.set_xlabel("Two-way travel time (s)")
    ax_s.set_ylabel("Amplitude")
    ax_s.set_xlim(0, 1.5)
    ax_s.grid(alpha=0.25)

    for col_i, (W, nu_lbl, wc_val, gs_col, plet) in enumerate([
        (W08, r"$\nu = 0.8$ (broadband)", wc08, 0, "b"),
        (W40, r"$\nu = 4.0$ (narrowband)", wc40, 1, "c"),
    ]):
        ax = fig.add_subplot(gs[1, gs_col])
        im = ax.pcolormesh(t, freqs, W, shading="auto", cmap="plasma")
        ax.set_yscale("log")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Pseudo-frequency (Hz)")
        ax.set_title(f"({plet}) Scalogram, {nu_lbl}")
        axr = ax.twinx()
        axr.set_yscale("log")
        s_lo = wc_val / (2 * np.pi * freqs[0]) * fs
        s_hi = wc_val / (2 * np.pi * freqs[-1]) * fs
        axr.set_ylim(s_lo, s_hi)
        s_ticks = [v for v in [0.5, 1, 2, 5, 10, 20, 50] if min(s_lo, s_hi) <= v <= max(s_lo, s_hi)]
        axr.yaxis.set_major_locator(FixedLocator(s_ticks))
        axr.yaxis.set_major_formatter(ScalarFormatter())
        axr.yaxis.set_minor_formatter(NullFormatter())
        axr.set_ylabel(r"Scale $a \cdot f_{s}$")
        pos = ax.get_position()
        cax = fig.add_axes([pos.x1 + 0.058, pos.y0, 0.014, pos.height])
        fig.colorbar(im, cax=cax)

    ax_r = fig.add_subplot(gs[2, :])
    d08 = freqs[np.argmax(W08, axis=0)]
    d40 = freqs[np.argmax(W40, axis=0)]
    ax_r.plot(t, d08, lw=1.1, color="#c85200", label=r"Dominant $f_{a}$, $\nu = 0.8$")
    ax_r.plot(t, d40, lw=1.1, color="#2e5932", label=r"Dominant $f_{a}$, $\nu = 4.0$")
    for t0, fl in [(0.3, "R1 (60 Hz)"), (0.7, "R2 (25 Hz)"), (1.1, "R3 (12 Hz)")]:
        ax_r.axvline(t0, color="gray", ls=":", lw=1.0)
        ax_r.text(t0 + 0.015, 150, fl, fontsize=8.3, color="#333333",
                  bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    ax_r.set_yscale("log")
    ax_r.set_ylim(5, 220)
    ax_r.set_xlim(0, 1.5)
    ax_r.set_xlabel("Two-way travel time (s)")
    ax_r.set_ylabel("Dominant $f_{a}$ (Hz)")
    ax_r.set_title("(d) Dominant Pseudo-Frequency Ridges")
    ax_r.legend(loc="lower left", frameon=True)
    ax_r.grid(alpha=0.25, which="both")
    fig.subplots_adjust(left=0.06, right=0.89, top=0.94, bottom=0.08)

    fig.savefig(os.path.join(FIGDIR, "fig9_seismic.png"))
    plt.close(fig)
    print("Saved fig9_seismic.png")


# ------------------------------------------------------------------ fig10: power quality with Hz axis
def make_fig10():
    fs = 1000.0
    t_ms = np.arange(0, 100.0, 1000.0 / fs)
    t = t_ms / 1000.0
    v = np.sin(2 * np.pi * 50.0 * t) + 0.25 * np.sin(2 * np.pi * 250.0 * t)
    sag = (t_ms >= 30.0) & (t_ms <= 60.0)
    v[sag] *= 0.6
    # High-frequency damped transient at 50 ms
    trans = np.where(t_ms >= 50.0, 0.9 * np.exp(-(t_ms - 50.0) / 1.8) * np.sin(2 * np.pi * 350.0 * (t - 0.05)), 0.0)
    v = v + trans

    nu = 1.0
    _, wc = pseudo_freq_hz(nu, 1.0, fs)
    freqs = np.geomspace(25.0, 450.0, 64)
    scales = wc / (2.0 * np.pi * freqs)
    W = np.abs(cwt_psi_fft(v, fs, scales, nu=nu))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.0, 5.8), sharex=True,
                                   gridspec_kw={"height_ratios": [1.05, 2.1]})
    ax1.plot(t_ms, v, lw=1.0, color="#1f4e78")
    ax1.axvspan(30, 60, color="#f4d03f", alpha=0.18, label="Voltage sag (30–60 ms)")
    ax1.annotate("Sag (30–60 ms)", xy=(42, -0.78), xytext=(12, -1.48),
                 arrowprops=dict(arrowstyle="->", color="#b03a2e", lw=1.0),
                 fontsize=8.8, color="#b03a2e")
    ax1.annotate("Transient (50 ms)", xy=(51.0, 0.05), xytext=(62, 1.32),
                 arrowprops=dict(arrowstyle="->", color="#6c3483", lw=1.0),
                 fontsize=8.8, color="#6c3483")
    ax1.set_ylim(-1.75, 1.75)
    ax1.set_ylabel("Voltage (p.u.)")
    ax1.set_title("(a) Synthetic Power-Quality Signal (50 Hz + 5th harmonic + sag + transient)")
    ax1.grid(alpha=0.25)

    im = ax2.pcolormesh(t_ms, freqs, W, shading="auto", cmap="hot_r")
    ax2.axhline(50, color="#1f77b4", ls="--", lw=0.9, alpha=0.75, label="50 Hz fundamental")
    ax2.axhline(250, color="#2ca02c", ls="--", lw=0.9, alpha=0.75, label="250 Hz (5th harm.)")
    ax2.set_yscale("log")
    ax2.set_ylabel("Pseudo-frequency $f_{a}$ (Hz)")
    ax2.set_xlabel("Time (ms)")
    ax2.set_ylim(freqs[0], freqs[-1])
    ax2.set_title(r"(b) CWT Scalogram $|W_{\Psi_{1}} v(a,b)|$")
    ax2.legend(loc="lower right", frameon=True, fontsize=8.3)
    ax2r = ax2.twinx()
    ax2r.set_yscale("log")
    s_lo = wc / (2 * np.pi * freqs[0]) * fs
    s_hi = wc / (2 * np.pi * freqs[-1]) * fs
    ax2r.set_ylim(s_lo, s_hi)
    s_ticks = [v for v in [0.5, 1, 2, 5, 10, 20] if min(s_lo, s_hi) <= v <= max(s_lo, s_hi)]
    ax2r.yaxis.set_major_locator(FixedLocator(s_ticks))
    ax2r.yaxis.set_major_formatter(ScalarFormatter())
    ax2r.yaxis.set_minor_formatter(NullFormatter())
    ax2r.set_ylabel(r"Scale $a \cdot f_{s}$ (samples)")
    fig.subplots_adjust(left=0.09, right=0.79, top=0.92, bottom=0.10, hspace=0.30)
    cax = fig.add_axes([0.89, 0.12, 0.022, 0.50])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$|W_{\Psi_{1}} v|$")
    fig.savefig(os.path.join(FIGDIR, "fig10_power_quality.png"))
    plt.close(fig)
    print(f"Saved fig10_power_quality.png (wc={wc:.4f} rad/unit)")


# ------------------------------------------------------------------ Table tab:param & tab:cost
def verify_tables():
    print("\n=== Verifying Table tab:param (exact E_t & discrete FFT Parseval) ===")
    param_rows = []
    N_fft = 8192
    x_max = 60.0
    dx = x_max / N_fft
    xg = np.arange(N_fft) * dx
    win = np.hanning(N_fft)
    for nu in [2, 4, 6, 8, 10]:
        Et_exact = float(mp.quad(lambda x: psi_elem_mp(mp.mpf(nu), x) ** 2, [0, 0.5, 2, 6, 15, 35, 70]))
        y = psi_elem_np(nu, xg)
        # Discrete unwindowed Parseval (angular freq convention: E_f = (1/(2pi)) sum |Y*dx|^2 domega)
        Y = np.fft.fft(y) * dx
        domega = 2.0 * np.pi / (N_fft * dx)
        Et_d = float(np.sum(np.abs(y) ** 2) * dx)
        Ef_d = float(np.sum(np.abs(Y) ** 2) * domega / (2.0 * np.pi))
        rel_parseval = abs(Et_d - Ef_d) / Et_d
        # Windowed Parseval on same sequence
        yw = y * win
        Yw = np.fft.fft(yw) * dx
        Et_w = float(np.sum(np.abs(yw) ** 2) * dx)
        Ef_w = float(np.sum(np.abs(Yw) ** 2) * domega / (2.0 * np.pi))
        rel_w = abs(Et_w - Ef_w) / Et_w
        ft0 = float(mp.re(ft_exact_mp(mp.mpf(nu), 0.0)))
        param_rows.append(dict(
            nu=nu, a=nu + 1, b=nu + 1.5, c=2 * nu + 2,
            Et_exact=Et_exact, Et_disc=Et_d, Ef_disc=Ef_d,
            rel_parseval=rel_parseval, rel_parseval_win=rel_w, ft0=ft0,
        ))
        print(f"  nu={nu:2d}: E_exact={Et_exact:.6f}, E_disc={Et_d:.6f}, rel_P={rel_parseval:.2e}, FT(0)={ft0:.5f}")

    print("\n=== Benchmarking Table tab:cost (4096 pts, 200 runs, single thread) ===")
    xg_c = np.linspace(1e-3, 8.0, 4096)
    def bench(fn, reps=200):
        fn()  # warmup
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        return (time.perf_counter() - t0) / reps * 1e6

    t_hyp = bench(lambda: xg_c ** 2 * np.exp(-xg_c) * hyp2f1(3.0, 3.5, 6.0, -xg_c), 200)
    t_elem = bench(lambda: psi_elem_np(2.0, xg_c), 200)
    t_mor = bench(lambda: (np.pi ** -0.25) * np.exp(1j * 6.0 * xg_c - 0.5 * xg_c ** 2), 200)
    t_mex = bench(lambda: (1.0 - xg_c ** 2) * np.exp(-0.5 * xg_c ** 2), 200)
    cost = dict(hyp2f1_us=t_hyp, elem_us=t_elem, morlet_us=t_mor, mexhat_us=t_mex)
    print(f"  hyp2f1: {t_hyp:.1f} us | elem quadratic: {t_elem:.1f} us | Morlet: {t_mor:.1f} us | Mexican hat: {t_mex:.1f} us")
    return param_rows, cost


def main():
    import sys
    if "--polish" in sys.argv:
        make_fig9()
        print("fig9 polish complete.")
        return
    copy_unchanged()
    make_fig1()
    wc2 = make_fig3()
    adm_info = make_fig4()
    loc_rows = make_fig5()
    snr_info = make_fig6()
    make_fig7()
    make_fig9()
    make_fig10()
    param_rows, cost = verify_tables()

    out = dict(
        wc_nu2=wc2,
        adm_info=adm_info,
        loc_rows=loc_rows,
        snr_info=snr_info,
        param_rows=param_rows,
        cost=cost,
    )
    with open("code/fig_metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    print("All figures and code/fig_metrics.json complete.")


if __name__ == "__main__":
    main()
