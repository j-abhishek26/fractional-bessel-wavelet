#!/usr/bin/env python3
"""
Real-MRI validation of the 2-D isotropic Bessel-hypergeometric filter bank (Reviewer comment M2).

Updated for reproducibility and fairness:
  * Precomputes each noisy Rician realization once per (sigma, subject, slice) so every
    method and every hyperparameter config is evaluated on the exact same noisy image.
  * Uses a fixed local RNG for empirical band-noise std estimation.
  * Reports PSNR, SSIM, SNR, CNR, EPI, and Dice(WM) as mean +- SD over test slices,
    plus paired Wilcoxon signed-rank p-values (PSNR) vs. the proposed bank.
  * Highlights the best mean value per (sigma, metric) in bold in mri_table.tex (m9).
  * Logs NIfTI acquisition metadata (matrix shape, voxel spacing) from the loaded volumes.
  * Note on classical Bessel kernel: |J_0(r/s) exp(-r^2/(2 s^2))| normalised to unit sum,
    matching the non-negative smoothing role of Psi_nu^(2) inside D_j = L_{j-1} - L_j.

DATA  : IXI dataset (Imperial College London / Hammersmith / Guy's), T1-weighted brain MRI,
        licence CC BY-SA 3.0, http://brain-development.org/ixi-dataset/
        Direct file: http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar
"""
import argparse, itertools, json, os, sys, tarfile, time, urllib.request
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.cluster.vq import kmeans2
from scipy.signal import fftconvolve
from scipy.special import hyp2f1, j0
from scipy.stats import wilcoxon
from skimage.filters import threshold_otsu
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.restoration import denoise_nl_means
from skimage.transform import resize
import pywt

try:
    import nibabel as nib
except ImportError:
    sys.exit("pip install nibabel")
try:
    import bm3d as _bm3d
except ImportError:
    _bm3d = None

IXI_URL = "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar"
NOISE_SEED = 2026
BAND_SEED = 12345


def stream_ixi(n, outdir="ixi_t1"):
    os.makedirs(outdir, exist_ok=True)
    existing = sorted(
        os.path.join(outdir, f) for f in os.listdir(outdir) if f.endswith(".nii.gz")
    )
    if len(existing) >= n:
        print(f"Using {n} cached IXI volumes from {outdir}")
        return existing[:n]
    paths = []
    with urllib.request.urlopen(IXI_URL, timeout=60) as r, tarfile.open(fileobj=r, mode="r|") as tf:
        for m in tf:
            if m.isfile() and m.name.endswith(".nii.gz"):
                p = os.path.join(outdir, os.path.basename(m.name))
                if not os.path.exists(p):
                    with open(p, "wb") as f:
                        f.write(tf.extractfile(m).read())
                    print("downloaded", os.path.basename(p), flush=True)
                else:
                    print("cached", os.path.basename(p), flush=True)
                paths.append(p)
                if len(paths) >= n:
                    break
    return paths


def load_slices(path, step=6, size=256):
    img_nib = nib.load(path)
    shape = tuple(int(x) for x in img_nib.shape)
    zooms = tuple(round(float(x), 3) for x in img_nib.header.get_zooms()[:3])
    vol = np.asarray(img_nib.dataobj, dtype=np.float64)
    vol = np.squeeze(vol)
    # Choose the smallest axis as axial/stacking axis (IXI T1 typically 256x256x150)
    ax = int(np.argmin(vol.shape))
    vol = np.moveaxis(vol, ax, 0)
    n = vol.shape[0]
    out = []
    for k in range(int(0.35 * n), int(0.65 * n), step):
        s = resize(vol[k], (size, size), anti_aliasing=True, preserve_range=True)
        hi = np.percentile(s, 99.5)
        if hi <= 0:
            continue
        out.append(np.clip(s / hi, 0, 1))
    meta = dict(file=os.path.basename(path), shape=shape, zooms_mm=zooms, n_slices=len(out))
    return out, meta


def synthetic_slices(n=6, size=256):
    """Smoke-test phantom ONLY. Never use as clinical evidence."""
    rgen = np.random.default_rng(7)
    out = []
    yy, xx = np.mgrid[:size, :size] - size / 2
    for i in range(n):
        r = np.hypot(yy, xx)
        im = (
            np.where(r < 100, 0.55, 0.0)
            + np.where(r < 70, 0.25, 0.0)
            + np.where(r < 22 + 3 * i, -0.2, 0.0)
        )
        im = ndi.gaussian_filter(im, 1.5) + 0.04 * ndi.gaussian_filter(rgen.standard_normal(im.shape), 3)
        out.append(np.clip(im, 0, 1))
    return out


def add_rician(x, sigma, rgen):
    return np.hypot(x + sigma * rgen.standard_normal(x.shape), sigma * rgen.standard_normal(x.shape))


# --------------------------------------------------------------------------- kernels / denoisers
def psi2d_kernel(nu, s, truncate=7.0):
    R = int(np.ceil(truncate * s))
    y, x = np.mgrid[-R:R + 1, -R:R + 1]
    t = np.hypot(y, x) / s
    k = t ** nu * np.exp(-t) * hyp2f1(nu + 1, nu + 1.5, 2 * nu + 2, -t)
    return k / k.sum()


def bessel_kernel(s, truncate=4.0):
    """Non-negative radial Bessel baseline: |J_0(r/s)| exp(-r^2/(2 s^2)), sum-normalised."""
    R = int(np.ceil(truncate * s))
    y, x = np.mgrid[-R:R + 1, -R:R + 1]
    t = np.hypot(y, x) / s
    k = np.abs(j0(t)) * np.exp(-t ** 2 / 2)
    return k / k.sum()


_BAND_STD_CACHE = {}


def _band_noise_sd(cache_key, ker):
    if cache_key not in _BAND_STD_CACHE:
        wgen = np.random.default_rng(BAND_SEED)
        white = wgen.standard_normal((128, 128))
        wL = fftconvolve(white, ker, mode="same")
        _BAND_STD_CACHE[cache_key] = float(np.std(white - wL))
    return _BAND_STD_CACHE[cache_key]


def bank_denoise(img, kernel_fn, tag, scales, k_thr, sigma):
    """Undecimated isotropic bank: bands D_j = L_{j-1} - L_j (zero-mean by construction), soft-threshold."""
    L_prev = img
    out = np.zeros_like(img)
    for s in scales:
        ker = kernel_fn(s)
        L = fftconvolve(L_prev, ker, mode="same")
        D = L_prev - L
        sd = _band_noise_sd((tag, round(float(s), 6)), ker)
        thr = k_thr * sigma * sd
        out += np.sign(D) * np.maximum(np.abs(D) - thr, 0)
        L_prev = L
    return np.clip(out + L_prev, 0, 1)


def wavelet_denoise(img, wname, k_thr, sigma, level=3):
    c = pywt.wavedec2(img, wname, level=level)
    c = [c[0]] + [tuple(pywt.threshold(b, k_thr * sigma, "soft") for b in lev) for lev in c[1:]]
    return np.clip(pywt.waverec2(c, wname)[:img.shape[0], :img.shape[1]], 0, 1)


def perona_malik(img, n_iter, kappa, dt=0.15):
    u = img.copy()
    for _ in range(n_iter):
        gn = np.roll(u, -1, 0) - u
        gs = np.roll(u, 1, 0) - u
        ge = np.roll(u, -1, 1) - u
        gw = np.roll(u, 1, 1) - u
        c = lambda g: np.exp(-(g / kappa) ** 2)
        u = u + dt * (c(gn) * gn + c(gs) * gs + c(ge) * ge + c(gw) * gw)
    return np.clip(u, 0, 1)


def methods(sigma):
    M = {}
    M["Proposed"] = (
        lambda im, nu, k, sc: bank_denoise(
            im, lambda s: psi2d_kernel(nu, s), ("psi", nu), tuple(sc * x for x in (1.5, 3.0, 6.0)), k, sigma
        ),
        dict(nu=[1.0, 2.0, 3.0, 4.0], k=[0.8, 1.2, 1.6, 2.0, 2.5], sc=[0.2, 0.35, 0.6, 1.0]),
    )
    M["Bessel (classical)"] = (
        lambda im, k, sc: bank_denoise(
            im, bessel_kernel, ("bessel",), tuple(sc * x for x in (1.5, 3.0, 6.0)), k, sigma
        ),
        dict(k=[0.8, 1.2, 1.6, 2.0, 2.5], sc=[0.2, 0.35, 0.6, 1.0]),
    )
    M["db4"] = (
        lambda im, k: wavelet_denoise(im, "db4", k, sigma),
        dict(k=[1.0, 1.5, 2.0, 2.5, 3.0]),
    )
    M["sym8"] = (
        lambda im, k: wavelet_denoise(im, "sym8", k, sigma),
        dict(k=[1.0, 1.5, 2.0, 2.5, 3.0]),
    )
    M["NLM"] = (
        lambda im, h: np.clip(
            denoise_nl_means(im, patch_size=5, patch_distance=6, h=h * sigma, sigma=sigma, fast_mode=True),
            0, 1,
        ),
        dict(h=[0.6, 0.8, 1.0, 1.2]),
    )
    M["Anisotropic diff."] = (
        lambda im, n, kappa: perona_malik(im, n, kappa * sigma * 4),
        dict(n=[5, 10, 20], kappa=[0.5, 1.0, 2.0]),
    )
    if _bm3d is not None:
        M["BM3D"] = (
            lambda im, f: np.clip(_bm3d.bm3d(im, sigma_psd=f * sigma), 0, 1),
            dict(f=[0.8, 1.0, 1.2]),
        )
    return M


def grid(d):
    keys = list(d)
    for vals in itertools.product(*[d[k] for k in keys]):
        yield dict(zip(keys, vals))


def roi_masks(clean):
    fg = clean > threshold_otsu(clean) * 0.5
    fg = ndi.binary_fill_holes(ndi.binary_closing(fg, iterations=3))
    vals = clean[fg]
    c, _ = kmeans2(vals[::7].reshape(-1, 1), 3, minit="++", seed=1)
    cent = np.sort(c.ravel())  # CSF < GM < WM
    cls = np.argmin(np.abs(clean[..., None] - cent[None, None, :]), axis=2)
    wm = ndi.binary_erosion((cls == 2) & fg, iterations=3)
    gm = ndi.binary_erosion((cls == 1) & fg, iterations=2)
    if wm.sum() < 10:
        wm = (cls == 2) & fg
    if gm.sum() < 10:
        gm = (cls == 1) & fg
    return fg, wm, gm, cent


def compute_metrics(den, clean, fg, wm, gm, cent):
    psnr = float(peak_signal_noise_ratio(clean, den, data_range=1.0))
    ssim = float(structural_similarity(clean, den, data_range=1.0))
    mse_fg = float(np.mean((clean[fg] - den[fg]) ** 2))
    sig_fg = float(np.mean(clean[fg] ** 2))
    snr = float(10 * np.log10(sig_fg / (mse_fg + 1e-15)))
    cnr = float(abs(den[wm].mean() - den[gm].mean()) / np.sqrt(den[wm].var() + den[gm].var() + 1e-12))
    lap = lambda z: ndi.laplace(z)[fg]
    epi = float(np.corrcoef(lap(clean), lap(den))[0, 1])
    cls = np.argmin(np.abs(den[..., None] - cent[None, None, :]), axis=2)
    ref = np.argmin(np.abs(clean[..., None] - cent[None, None, :]), axis=2)
    a, b = (cls == 2) & fg, (ref == 2) & fg
    dice = float(2 * (a & b).sum() / (a.sum() + b.sum() + 1e-12))
    return dict(PSNR=psnr, SSIM=ssim, SNR=snr, CNR=cnr, EPI=epi, Dice=dice)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nifti", nargs="*")
    ap.add_argument("--download-ixi", type=int, default=0)
    ap.add_argument("--cache-dir", default="ixi_t1")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n-tune", type=int, default=2)
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--noise", nargs="*", type=float, default=[0.03, 0.05, 0.09])
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    metas = []
    if a.synthetic:
        subjects = [synthetic_slices(4) for _ in range(5)]
    else:
        paths = list(a.nifti or [])
        if a.download_ixi:
            paths += stream_ixi(a.download_ixi, outdir=a.cache_dir)
        if not paths:
            sys.exit("give --nifti, --download-ixi N or --synthetic")
        subjects = []
        for p in paths:
            sl, meta = load_slices(p, step=a.step)
            subjects.append(sl)
            metas.append(meta)

    tune, test = subjects[:a.n_tune], subjects[a.n_tune:]
    n_test_slices = sum(len(s) for s in test)
    print(
        f"{len(tune)} tuning subjects, {len(test)} test subjects, "
        f"{n_test_slices} test slices, BM3D={'yes' if _bm3d else 'no'}",
        flush=True,
    )

    # Precompute fixed noisy slices so every method and config sees identical noise
    rgen = np.random.default_rng(NOISE_SEED)
    tune_pairs = {}
    test_pairs = {}
    for sig in a.noise:
        tune_pairs[sig] = [(clean, add_rician(clean, sig, rgen)) for sl in tune for clean in sl[:2]]
        test_pairs[sig] = [
            (si, ki, clean, add_rician(clean, sig, rgen))
            for si, sl in enumerate(test)
            for ki, clean in enumerate(sl)
        ]

    # Precompute ROI masks for test slices
    test_masks = {}
    for si, sl in enumerate(test):
        for ki, clean in enumerate(sl):
            test_masks[(si, ki)] = roi_masks(clean)

    rows, best_cfgs = [], {}
    for sig in a.noise:
        print(f"\n=== Noise sigma = {sig*100:.0f}% ===", flush=True)
        M = methods(sig)
        for name, (fn, g) in M.items():
            bestp, bestc = -1e9, None
            t0 = time.perf_counter()
            for cfg in grid(g):
                ps = [
                    peak_signal_noise_ratio(clean, fn(noisy, **cfg), data_range=1.0)
                    for clean, noisy in tune_pairs[sig]
                ]
                mp_val = float(np.mean(ps))
                if mp_val > bestp:
                    bestp, bestc = mp_val, cfg
            dt = time.perf_counter() - t0
            best_cfgs[f"{sig:.2f}|{name}"] = dict(cfg=bestc, tune_psnr=bestp, tune_s=round(dt, 2))
            print(f"  tuned {name:20s} best={bestc}  PSNR={bestp:.2f} dB ({dt:.1f}s)", flush=True)

        # Evaluate on test slices
        for si, ki, clean, noisy in test_pairs[sig]:
            fg, wm, gm, cent = test_masks[(si, ki)]
            res = {"Noisy": noisy}
            for name, (fn, _) in M.items():
                res[name] = fn(noisy, **best_cfgs[f"{sig:.2f}|{name}"]["cfg"])
            for name, den in res.items():
                rows.append(
                    dict(
                        sigma=sig,
                        subject=si,
                        slice=ki,
                        method=name,
                        **compute_metrics(den, clean, fg, wm, gm, cent),
                    )
                )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.outdir, "mri_results.csv"), index=False)
    metric_cols = ["PSNR", "SSIM", "SNR", "CNR", "EPI", "Dice"]
    summ = df.groupby(["sigma", "method"])[metric_cols].agg(["mean", "std"])
    summ.to_csv(os.path.join(a.outdir, "mri_summary.csv"))

    # Paired Wilcoxon signed-rank test (PSNR) vs Proposed
    w_rows = []
    w_map = {}
    for sig in a.noise:
        d = df[df.sigma == sig]
        prop = d[d.method == "Proposed"].sort_values(["subject", "slice"])
        for m in d.method.unique():
            if m == "Proposed":
                w_map[(sig, m)] = None
                continue
            o = d[d.method == m].sort_values(["subject", "slice"])
            try:
                p = float(wilcoxon(prop["PSNR"].values, o["PSNR"].values).pvalue)
            except ValueError:
                p = float("nan")
            w_rows.append(dict(sigma=sig, method=m, p_wilcoxon_PSNR_vs_proposed=p))
            w_map[(sig, m)] = p
    pd.DataFrame(w_rows).to_csv(os.path.join(a.outdir, "mri_wilcoxon.csv"), index=False)

    # Save metadata + tuned configs
    meta_out = dict(
        n_tune_subjects=len(tune),
        n_test_subjects=len(test),
        n_test_slices=n_test_slices,
        step=a.step,
        noise_levels=a.noise,
        bm3d_available=_bm3d is not None,
        volumes=metas,
        tuned_configs=best_cfgs,
    )
    with open(os.path.join(a.outdir, "mri_metadata.json"), "w") as f:
        json.dump(meta_out, f, indent=2)

    # Emit LaTeX table with bold best denoiser per (sigma, metric) and Wilcoxon p-value (m9)
    order = ["Noisy", "Proposed", "Bessel (classical)", "db4", "sym8", "NLM", "Anisotropic diff.", "BM3D"]
    order = [m for m in order if m in df.method.unique()]
    with open(os.path.join(a.outdir, "mri_table.tex"), "w") as f:
        f.write(
            "\\begin{tabular}{@{}llccccccc@{}}\n\\toprule\n"
            "$\\sigma$ & Method & PSNR (dB) & SSIM & SNR (dB) & CNR & EPI & Dice(WM) & $p$ (vs.\\ Prop.)\\\\\n"
            "\\midrule\n"
        )
        for idx, sig in enumerate(a.noise):
            sub = summ.loc[sig]
            # Best value among all methods (excluding Noisy for fairness)
            cand = [m for m in order if m != "Noisy"]
            best_vals = {c: max(sub.loc[m, (c, "mean")] for m in cand) for c in metric_cols}
            for mi, m in enumerate(order):
                r = sub.loc[m]
                sig_lbl = f"{sig*100:.0f}\\%" if mi == 0 else ""
                cells = []
                for c in metric_cols:
                    mu, sd = r[(c, "mean")], r[(c, "std")]
                    txt = f"{mu:.2f}$\\pm${sd:.2f}" if c in ("PSNR", "SNR") else f"{mu:.3f}$\\pm${sd:.3f}"
                    if m != "Noisy" and abs(mu - best_vals[c]) < 1e-12:
                        txt = f"\\textbf{{{txt}}}"
                    cells.append(txt)
                pv = w_map[(sig, m)]
                if m == "Proposed":
                    pstr = "---"
                elif pv is None or np.isnan(pv):
                    pstr = "n/a"
                elif pv < 1e-3:
                    pstr = "$<10^{-3}$"
                else:
                    pstr = f"{pv:.3f}"
                f.write(f"{sig_lbl} & {m} & " + " & ".join(cells) + f" & {pstr} \\\\\n")
            if idx < len(a.noise) - 1:
                f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    print("\n=== SUMMARY ===")
    print(summ.round(3).to_string())
    print("\nSaved mri_results.csv, mri_summary.csv, mri_wilcoxon.csv, mri_metadata.json, mri_table.tex")


if __name__ == "__main__":
    main()
