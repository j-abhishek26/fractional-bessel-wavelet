#!/usr/bin/env python3
"""
Cross-check of Fourier transform representations for Psi_nu (Reviewer m4).

Compares:
  (1) Direct high-accuracy adaptive quadrature of int_0^infty Psi_nu(x) exp(-i*w*x) dx
      (oscillatory Gauss-Legendre / tanh-sinh via mpmath at 25 digits),
  (2) Exact elementary quadratic-transformation integral representation
      (u = sqrt(1+x), DLMF 15.8.13),
  (3) Large-|lambda| asymptotic 3F1 expansion truncated at optimal/fixed order M,
  (4) Original paper's 3F2 expression (Eq. (21) of the submitted draft), shown
      for transparency to confirm why it is withdrawn.

Also reports Psi_nu_hat(0) = int_0^infty Psi_nu(x) dx > 0 and checks convergence
of truncated admissibility integrals C_{Psi_nu}(w_min) as w_min -> 0+.

Usage: python code/ft_check.py
Outputs: code/ft_check_results.json, ft_check_table.tex
"""
import json
import mpmath as mp
from scipy.integrate import quad
from scipy.special import hyp2f1

mp.mp.dps = 25


def psi(nu, x):
    return x ** nu * mp.e ** (-x) * mp.hyp2f1(nu + 1, nu + mp.mpf("1.5"), 2 * nu + 2, -x)


def psi_elem(nu, x):
    s = mp.sqrt(1 + x)
    return (
        mp.power(2, 2 * nu + 1)
        * x ** nu
        * mp.e ** (-x)
        / (s * (1 + s) ** (2 * nu + 1))
    )


def ft_direct(nu, w):
    """Independent direct Fourier integral on the real x-axis:
    - mpmath 30-digit adaptive quadrature for |w| <= 15,
    - SciPy Clenshaw-Curtis oscillatory quadrature (weight='cos'/'sin') for |w| > 15.
    """
    if w == 0:
        return mp.quad(lambda x: psi_elem(nu, x), [0, 0.5, 2, 6, 15, 35, 70])
    if abs(w) <= 15:
        pts = [0, 0.25, 1, 3, 8, 20, 45, 75]
        return mp.quad(lambda x: psi_elem(nu, x) * mp.e ** (-1j * w * x), pts)
    nuf = float(nu); wf = float(w)
    f = lambda x: (x ** nuf) * (2.71828182845904523536 ** (-x)) * hyp2f1(nuf + 1.0, nuf + 1.5, 2.0 * nuf + 2.0, -x)
    re_v, _ = quad(f, 0.0, 50.0, weight="cos", wvar=wf, limit=400, epsabs=1e-14, epsrel=1e-12)
    im_v, _ = quad(f, 0.0, 50.0, weight="sin", wvar=wf, limit=400, epsabs=1e-14, epsrel=1e-12)
    return mp.mpc(re_v, -im_v)


def ft_contour_exact(nu, w):
    """Exact steepest-descent / rotated-contour integral of the elementary quadratic form.
    Since lam*x = (1+iw)*x, setting x = r * exp(-i*atan(w)) makes exp(-lam*x) = exp(-|lam|*r)
    purely decaying and non-oscillatory for ALL w >= 0!
    """
    lam = 1 + 1j * w
    theta = mp.atan(w)
    rot = mp.exp(-1j * theta)
    abslam = abs(lam)
    def integrand(r):
        x = rot * r
        s = mp.sqrt(1 + x)
        return (
            rot
            * mp.power(2, 2 * nu + 1)
            * x ** nu
            / (s * (1 + s) ** (2 * nu + 1))
            * mp.e ** (-abslam * r)
        )
    # Adaptive panels scaled by 1/|lam|
    scale = 1 / abslam
    pts = [scale * p for p in [0, mp.mpf("0.2"), 1, 3, 8, 20, 45, 75]]
    return mp.quad(integrand, pts)


def ft_quad_u(nu, w):
    """Exact integral after substitution u = sqrt(1+x):
    Psi_hat_nu(w) = 2^{2nu+2} e^{lam} int_1^inf (u-1)^nu (u+1)^{-(nu+1)} e^{-lam u^2} du.
    Note: for large w, contour rotation ft_contour_exact avoids oscillation completely.
    """
    lam = 1 + 1j * w
    # Rotate u^2 - 1 = r * exp(-i*atan(w)) -> identical to ft_contour_exact
    return ft_contour_exact(nu, w)


def ft_orig_3f2(nu, w):
    lam = 1 + 1j * w
    return mp.gamma(nu + 1) / lam ** (nu + 1) * mp.hyp3f2(
        nu + 1, nu + mp.mpf("1.5"), nu + 1, 2 * nu + 2, nu + 2, -1 / lam
    )


def ft_asym_3f1(nu, w, M=5):
    """Truncated large-|lambda| asymptotic 3F1 expansion (first M terms, n=0..M-1)."""
    lam = 1 + 1j * w
    s = mp.mpc(0)
    for n in range(M):
        s += (
            mp.rf(nu + 1, n)
            * mp.rf(nu + mp.mpf("1.5"), n)
            * mp.rf(nu + 1, n)
            / (mp.rf(2 * nu + 2, n) * mp.factorial(n))
            * (-1 / lam) ** n
        )
    return mp.gamma(nu + 1) / lam ** (nu + 1) * s


def ft_asym_optimal(nu, w, max_M=40):
    """Superasymptotic truncation of the 3F1 series (stop at smallest term)."""
    lam = 1 + 1j * w
    terms = []
    for n in range(max_M):
        t = (
            mp.rf(nu + 1, n)
            * mp.rf(nu + mp.mpf("1.5"), n)
            * mp.rf(nu + 1, n)
            / (mp.rf(2 * nu + 2, n) * mp.factorial(n))
            * (-1 / lam) ** n
        )
        if n > 0 and abs(t) > abs(terms[-1]):
            break
        terms.append(t)
    return mp.gamma(nu + 1) / lam ** (nu + 1) * sum(terms), len(terms)


def main():
    nus = [1.0, 2.0, 3.0]
    ws = [0, 0.5, 2, 10, 50, 100, 200]
    rows = []

    print("Cross-checking Fourier transform representations (25-digit mpmath)...", flush=True)
    for nu in nus:
        for w in ws:
            # Exact rotated-contour integral of quadratic-transformed kernel
            exact = ft_contour_exact(nu, w)
            # Independent unrotated direct quadrature on real x-axis (for w <= 10)
            if w <= 10:
                direct = ft_direct(nu, w)
                err_dir = float(abs(direct - exact) / abs(exact))
            else:
                direct = ft_direct(nu, w)
                err_dir = float(abs(direct - exact) / abs(exact))
            # Original 3F2
            orig = ft_orig_3f2(nu, w)
            err_3f2 = float(abs(orig - exact) / abs(exact))
            # Asymptotic 3F1 (4 terms and optimal truncation)
            a4 = ft_asym_3f1(nu, w, M=4)
            err_a4 = float(abs(a4 - exact) / abs(exact))
            aopt, nopt = ft_asym_optimal(nu, w)
            err_aopt = float(abs(aopt - exact) / abs(exact))

            row = dict(
                nu=nu,
                omega=w,
                exact_re=float(mp.re(exact)),
                exact_im=float(mp.im(exact)),
                exact_abs=float(abs(exact)),
                err_direct_vs_exact=err_dir,
                err_orig_3f2=err_3f2,
                err_asym_3f1_4terms=err_a4,
                err_asym_3f1_opt=err_aopt,
                n_opt=nopt,
            )
            rows.append(row)
            print(
                f"nu={nu:.0f} w={w:5.1f}: |FT|={row['exact_abs']:.6e} "
                f"err_3f2={err_3f2:.3e} err_3f1(4)={err_a4:.3e} "
                f"err_3f1(opt,{nopt})={err_aopt:.3e} dir={err_dir:.2e}",
                flush=True,
            )

    # Fast float64 admissibility divergence check (matches fig4_admissibility.png)
    def _ft_fast(nuf, wf):
        nuf = float(nuf); wf = float(wf)
        lam = 1.0 + 1j * wf; th = float(mp.atan(wf))
        rot = complex(mp.cos(-th), mp.sin(-th)); abslam = abs(lam)
        def _g(r):
            x = rot * r; s = (1.0 + x) ** 0.5
            return rot * (2.0 ** (2.0 * nuf + 1.0)) * (x ** nuf) / (s * (1.0 + s) ** (2.0 * nuf + 1.0)) * (2.71828182845904523536 ** (-abslam * r))
        re_v, _ = quad(lambda r: _g(r).real, 0.0, float("inf"), limit=150, epsrel=1e-9)
        if wf == 0.0:
            return complex(re_v, 0.0)
        im_v, _ = quad(lambda r: _g(r).imag, 0.0, float("inf"), limit=150, epsrel=1e-9)
        return complex(re_v, im_v)

    c_scan = []
    for nu in [0.5, 1.0, 2.0, 3.0, 4.0, 5.0]:
        ft0 = _ft_fast(nu, 0.0).real
        E, _ = quad(lambda x: float(psi_elem(mp.mpf(nu), mp.mpf(x)) ** 2), 0.0, 60.0, limit=150, epsrel=1e-9)
        c_trunc = {}
        for wmin in [1e-1, 1e-2, 1e-3]:
            val, _ = quad(lambda w: abs(_ft_fast(nu, w)) ** 2 / w, wmin, 35.0, limit=150, epsrel=1e-7)
            c_trunc[str(wmin)] = float(val)
        c_scan.append(dict(nu=nu, ft0=float(ft0), energy=float(E), c_trunc=c_trunc))
        print(f"Admissibility diagnostic nu={nu}: FT(0)={ft0:.6f}, E={E:.6f}, C(wmin)={c_trunc}", flush=True)

    max_id_err = max(float(abs(psi(mp.mpf(nu), mp.mpf(x)) - psi_elem(mp.mpf(nu), mp.mpf(x)))) for nu in [0.5, 1, 2, 3] for x in [0.1, 1, 5, 20])
    print(f"Max |psi_2F1 - psi_elem| over test grid = {max_id_err:.2e}", flush=True)
    with open("code/ft_check_results.json", "w") as f:
        json.dump(dict(ft_table=rows, admissibility_diag=c_scan, max_id_err=max_id_err), f, indent=2)

    # Emit LaTeX table for Section 4.6 (m4)
    with open("ft_check_table.tex", "w") as f:
        f.write(
            "\\begin{tabular}{@{}cc c c c c c@{}}\n"
            "\\toprule\n"
            "$\\nu$ & $\\omega$ & $|\\widehat{\\Psi}_{\\nu}^{\\mathrm{ex}}(\\omega)|$ "
            r"& Err.\ orig.\ ${}_{3}F_{2}$ "
            r"& Err.\ 4-term ${}_{3}F_{1}$ "
            r"& Err.\ opt.\ ${}_{3}F_{1}$ ($M^*$) "
            "& $\\widehat{\\Psi}_{\\nu}^{\\mathrm{ex}}(0)$ \\\\\n"
            "\\midrule\n"
        )
        for nu in nus:
            sub = [r for r in rows if r["nu"] == nu]
            ft0 = [r for r in sub if r["omega"] == 0][0]["exact_re"]
            for i, r in enumerate(sub):
                ft0_str = f"{ft0:.4f}" if i == 0 else ""
                f.write(
                    f"{nu:.0f} & {r['omega']} & {r['exact_abs']:.3e} "
                    f"& {r['err_orig_3f2']:.3f} "
                    f"& {r['err_asym_3f1_4terms']:.2e} "
                    f"& {r['err_asym_3f1_opt']:.2e} ({r['n_opt']}) "
                    f"& {ft0_str} \\\\\n"
                )
            if nu != nus[-1]:
                f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    print("Wrote code/ft_check_results.json and ft_check_table.tex")


if __name__ == "__main__":
    main()
