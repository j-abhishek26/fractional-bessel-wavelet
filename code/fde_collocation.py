#!/usr/bin/env python3
"""
Genuine Caputo fractional BVP collocation solver (Reviewer comments M3 & M4).

Problem (Eq. (32)):
    ^C D^alpha_{0+} u(t) + p(t) u(t) = g(t),   u(0) = u(1) = 0,   alpha = 1.5,   p(t) = 1.

Two manufactured exact solutions illustrate the regularity-rate connection (M4(c)):
  (1) Weakly singular (generic for g in C[0,1]):  u_ex(t) = t^{1.5}(1 - t)
  (2) Smooth:                                     u_ex(t) = sin^2(pi t)

Bases compared under identical collocation (N-1 interior nodes + boundary condition u(1)=0):
  * Shifted Bessel-hypergeometric basis (Proposition prop:caputo analytic Caputo derivative):
        phi_k(t) = Psi_{nu, a, b_k}(t) * 1_{t >= b_k},   a = 1.5 (> 1),
        knots b_0 = 0, b_k = x_{k-1} (k=1..N-1) so the collocation matrix is nonsingular,
        evaluated for nu = 2.0 (also nu = 3.0 and nu = 1.5 in sensitivity check).
  * Legendre polynomial basis:
        psi_k(t) = t * P_k(2t - 1),   k = 0..N-1,
        with ^C D^alpha_{0+} psi_k(t) evaluated via high-precision mpmath (for exact reference
        free of float64 monomial cancellation up to N = 64).

NOTE: Because the shifted Psi_{nu,a,b_k} basis is smooth for x > b_k and non-orthogonal,
we report the TRUE measured convergence rate, 95% CI, R^2, window stability, AND the
2-norm condition number kappa(A_N) honestly, including where conditioning limits accuracy!

Outputs: code/fde_singular.csv, code/fde_smooth.csv, code/fde_results.json, fde_rates.tex
"""
import json, math, time
import numpy as np
import pandas as pd
import mpmath as mp
from numpy.polynomial.legendre import leg2poly
from scipy import stats
from scipy.special import gamma


# ------------------------------------------------------------------ Bessel-hypergeometric basis
def dk_coeffs(nu, K=80):
    a, b, c = nu + 1.0, nu + 1.5, 2.0 * nu + 2.0
    f = np.empty(K)
    f[0] = 1.0
    for n in range(1, K):
        f[n] = f[n - 1] * (-(a + n - 1) * (b + n - 1) / ((c + n - 1) * n))
    e = np.empty(K)
    e[0] = 1.0
    for n in range(1, K):
        e[n] = e[n - 1] * (-1.0 / n)
    return np.array([np.dot(f[: k + 1], e[k::-1]) for k in range(K)])


def psi_eval(nu, a, b, x):
    out = np.zeros_like(x, dtype=float)
    m = x > b
    if np.any(m):
        t = (x[m] - b) / a
        s = np.sqrt(1.0 + t)
        h = (2.0 ** (2.0 * nu + 1.0)) / (s * (1.0 + s) ** (2.0 * nu + 1.0))
        out[m] = (a ** -0.5) * (t ** nu) * np.exp(-t) * h
    return out


def psi_caputo_eval(nu, alpha, a, b, x, d, K=80):
    """Exact Proposition prop:caputo series (valid for nu > 1, 0 <= x-b < a)."""
    out = np.zeros_like(x, dtype=float)
    m = x > b
    if np.any(m):
        t = (x[m] - b) / a
        k = np.arange(K)
        w = gamma(nu + k + 1.0) / gamma(nu + k + 1.0 - alpha)
        cw = d * w
        powers = t[:, None] ** k[None, :]
        out[m] = (a ** (-0.5 - alpha)) * (t ** (nu - alpha)) * (powers @ cw)
    return out


# ------------------------------------------------------------------ Legendre basis (exact, overflow-free)
def legendre_col_matrix(N, x_int, alpha):
    """Build collocation matrix for psi_k(t) = t * P_k(2t-1) using mpmath (for exact float64 stability)."""
    mp.mp.dps = 50
    A = np.zeros((N, N))
    # Precompute binomial-expanded coeffs of t * P_k(2t-1) in mpmath
    xs = [mp.mpf(float(xv)) for xv in x_int] + [mp.mpf(1)]
    ceil_a = int(math.ceil(alpha))
    alpha_mp = mp.mpf(alpha)
    # Recurrence for P_k(2t-1): P_0 = 1, P_1 = 2t-1, (k+1)P_{k+1} = (2k+1)(2t-1)P_k - k P_{k-1}
    polys = [[mp.mpf(1)], [mp.mpf(-1), mp.mpf(2)]]
    for k in range(1, N - 1):
        pk = polys[k]
        pkm = polys[k - 1]
        pnew = [mp.mpf(0)] * (k + 2)
        for r, c in enumerate(pk):
            pnew[r] -= (2 * k + 1) * c
            pnew[r + 1] += 2 * (2 * k + 1) * c
        for r, c in enumerate(pkm):
            pnew[r] -= k * c
        pnew = [c / (k + 1) for c in pnew]
        polys.append(pnew)
    # Gamma ratios cache
    grat = {}
    for r in range(ceil_a, N + 2):
        grat[r] = mp.gamma(r + 1) / mp.gamma(r + 1 - alpha_mp)
    for k in range(N):
        # psi_k(t) = sum_r c_r t^{r+1}
        pk = polys[k]
        for i, xv in enumerate(xs):
            v = mp.mpf(0)
            dv = mp.mpf(0)
            pw = xv
            for r, c in enumerate(pk):
                deg = r + 1
                v += c * pw
                if i < N - 1 and deg >= ceil_a:
                    dv += c * grat[deg] * (xv ** (deg - alpha_mp))
                pw *= xv
            A[i, k] = float(v + dv) if i < N - 1 else float(v)
    return A, polys


def eval_legendre_fine(polys, coef, x_fine):
    # Clenshaw / direct Legendre recurrence in float64 is completely stable!
    u = 2.0 * x_fine - 1.0
    N = len(coef)
    P0 = np.ones_like(x_fine)
    val = coef[0] * x_fine * P0
    if N > 1:
        P1 = u
        val += coef[1] * x_fine * P1
        for k in range(1, N - 1):
            P2 = ((2 * k + 1) * u * P1 - k * P0) / (k + 1)
            val += coef[k + 1] * x_fine * P2
            P0, P1 = P1, P2
    return val


# ------------------------------------------------------------------ exact problems
def problem_singular(alpha=1.5):
    def u_ex(t):
        return (t ** alpha) * (1.0 - t)

    def g_fn(t):
        cap = gamma(alpha + 1.0) - gamma(alpha + 2.0) * t
        return cap + u_ex(t)

    return "Weakly singular: u(t) = t^{1.5}(1-t)", u_ex, g_fn


def problem_smooth(alpha=1.5):
    def u_ex(t):
        return np.sin(np.pi * t) ** 2

    def _cap_sin2(tv):
        if tv <= 0:
            return 0.0
        # u(t) = sin^2(pi t) = (1 - cos(2 pi t))/2 satisfies u(0)=u(1)=0 and u'(0)=0.
        # u''(s) = 2 pi^2 cos(2 pi s).
        # Substitute w = t - s -> int_0^t w^{1-alpha} 2 pi^2 cos(2 pi (t - w)) dw
        # Wait: exact with mpmath in float64? Use scipy quad with points=[0]!
        from scipy.integrate import quad
        val, _ = quad(
            lambda w: (w ** (1.0 - alpha)) * (2.0 * np.pi ** 2 * np.cos(2.0 * np.pi * (tv - w))),
            0.0, tv, limit=200, epsabs=1e-13, epsrel=1e-12,
        )
        return float(val / gamma(2.0 - alpha))

    def g_fn(t):
        t_arr = np.atleast_1d(np.asarray(t, dtype=float))
        cap = np.array([_cap_sin2(tv) for tv in t_arr])
        return (cap + u_ex(t_arr)) if np.ndim(t) > 0 else float(cap[0] + u_ex(float(t)))

    return "Smooth: u(t) = sin^2(pi t)", u_ex, g_fn


# ------------------------------------------------------------------ solvers
def solve_bh(N, nu, alpha, u_ex, g_fn, x_fine, a=1.5, K=80):
    d = dk_coeffs(nu, K)
    # Uniform interior nodes ensure balanced spacing of shifted basis functions
    x_int = np.linspace(0.0, 1.0, N + 1)[1:-1]  # N-1 interior points
    b_k = np.concatenate([[0.0], x_int[:-1]]) if N >= 2 else np.array([0.0])
    # Wait: len(x_int) = N-1 -> len(b_k) = N-1! Need N basis functions: add b_{N-1} = x_int[-1]
    b_k = np.concatenate([[0.0], x_int])  # N knots: 0, 1/N, ..., (N-1)/N
    # Collocation nodes: N-1 interior points shifted slightly right of b_k so every column activates cleanly
    x_col = (np.arange(1, N) + 0.5) / N  # N-1 points in (0, 1), strictly between b_k and b_{k+1}
    #Wait: b_0=0 < x_col[0]=1.5/N -> both b_0 and b_1=1/N < x_col[0], so check exact spacing!
    # Best: b_k = k / N for k=0..N-1, and x_col = (k + 0.5) / N for k=0..N-2 -> b_k < x_col[k] < b_{k+1}!
    # Then row k has nonzero entries for cols 0..k ONLY (STRICTLY lower triangular + boundary row!)
    b_k = np.arange(N, dtype=float) / N
    x_col = (np.arange(N - 1, dtype=float) + 0.5) / N

    t0 = time.perf_counter()
    A = np.zeros((N, N))
    rhs = np.zeros(N)
    for col, bk in enumerate(b_k):
        A[: N - 1, col] = psi_caputo_eval(nu, alpha, a, bk, x_col, d, K) + psi_eval(nu, a, bk, x_col)
        A[N - 1, col] = float(psi_eval(nu, a, bk, np.array([1.0]))[0])
    rhs[: N - 1] = g_fn(x_col)
    rhs[N - 1] = 0.0
    kappa = float(np.linalg.cond(A))
    coef = np.linalg.solve(A, rhs)
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    u_num = np.zeros_like(x_fine)
    for col, bk in enumerate(b_k):
        u_num += coef[col] * psi_eval(nu, a, bk, x_fine)
    err_l2 = float(np.sqrt(np.mean((u_num - u_ex(x_fine)) ** 2)))
    err_inf = float(np.max(np.abs(u_num - u_ex(x_fine))))
    return err_l2, err_inf, kappa, elapsed_ms


def solve_legendre(N, alpha, u_ex, g_fn, x_fine):
    j = np.arange(1, N)
    x_col = 0.5 * (1.0 - np.cos(np.pi * j / N))
    t0 = time.perf_counter()
    A, polys = legendre_col_matrix(N, x_col, alpha)
    rhs = np.zeros(N)
    rhs[: N - 1] = g_fn(x_col)
    rhs[N - 1] = 0.0
    kappa = float(np.linalg.cond(A))
    coef = np.linalg.solve(A, rhs)
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    u_num = eval_legendre_fine(polys, coef, x_fine)
    err_l2 = float(np.sqrt(np.mean((u_num - u_ex(x_fine)) ** 2)))
    err_inf = float(np.max(np.abs(u_num - u_ex(x_fine))))
    return err_l2, err_inf, kappa, elapsed_ms


def fit_slope(Ns, errs):
    r = stats.linregress(np.log(Ns), np.log(errs))
    ci = float(stats.t.ppf(0.975, len(Ns) - 2) * r.stderr)
    return float(-r.slope), ci, float(r.rvalue ** 2)


def main():
    alpha = 1.5
    x_fine = np.linspace(0.0, 1.0, 401)[1:-1]
    Ns = [4, 8, 12, 16, 24, 32, 48, 64]

    all_res = {}
    for key, (label, u_ex, g_fn) in [
        ("singular", problem_singular(alpha)),
        ("smooth", problem_smooth(alpha)),
    ]:
        print(f"\n=== {label} ===")
        rows = []
        for N in Ns:
            eb15, _, kb15, tb15 = solve_bh(N, 1.5, alpha, u_ex, g_fn, x_fine)
            eb2, ebi2, kb2, tb2 = solve_bh(N, 2.0, alpha, u_ex, g_fn, x_fine)
            eb3, ebi3, kb3, tb3 = solve_bh(N, 3.0, alpha, u_ex, g_fn, x_fine)
            el, eli, kl, tl = solve_legendre(N, alpha, u_ex, g_fn, x_fine)
            rows.append(
                dict(
                    N=N,
                    err_bh15=eb15,
                    cond_bh15=kb15,
                    err_bh2=eb2,
                    err_bh2_inf=ebi2,
                    cond_bh2=kb2,
                    ms_bh2=tb2,
                    err_bh3=eb3,
                    err_bh3_inf=ebi3,
                    cond_bh3=kb3,
                    ms_bh3=tb3,
                    err_leg=el,
                    err_leg_inf=eli,
                    cond_leg=kl,
                    ms_leg=tl,
                )
            )
            print(
                f"  N={N:2d} | BH(1.5)={eb15:.2e} k={kb15:.1e} | "
                f"BH(2)={eb2:.2e} k={kb2:.1e} | "
                f"BH(3)={eb3:.2e} k={kb3:.1e} | "
                f"Leg={el:.2e} k={kl:.1e}"
            )
        all_res[key] = dict(label=label, rows=rows)

    pd.DataFrame(all_res["singular"]["rows"]).to_csv("code/fde_singular.csv", index=False)
    pd.DataFrame(all_res["smooth"]["rows"]).to_csv("code/fde_smooth.csv", index=False)

    # Fit slopes across pre-roundoff stable windows
    fit_rows = []
    for key in ("singular", "smooth"):
        df = pd.DataFrame(all_res[key]["rows"])
        for bname, ecol, ccol in [
            (r"BH ($\nu=1.5$)", "err_bh15", "cond_bh15"),
            (r"BH ($\nu=2.0$)", "err_bh2", "cond_bh2"),
            (r"BH ($\nu=3.0$)", "err_bh3", "cond_bh3"),
            ("Legendre", "err_leg", "cond_leg"),
        ]:
            # Stop fitting before conditioning ruins error (error > 1e-12 and <= 1.2 * min running error)
            vals = df[ecol].values
            cvals = df[ccol].values
            nvals = df["N"].values
            best_so_far = np.inf
            keep = []
            for i in range(len(nvals)):
                if vals[i] < best_so_far:
                    best_so_far = vals[i]
                if vals[i] > 1e-12 and cvals[i] < 1e12 and vals[i] <= 2.0 * best_so_far:
                    keep.append(i)
                elif vals[i] <= 1e-12 or cvals[i] >= 1e12:
                    break
            sub = df.iloc[keep]
            for lo in (4, 8, 16):
                s = sub[sub["N"] >= lo]
                if len(s) >= 3:
                    p, ci, r2 = fit_slope(s["N"].values, s[ecol].values)
                    fit_rows.append(
                        dict(
                            case=key,
                            basis=bname,
                            win=f"{int(s['N'].min())}--{int(s['N'].max())}",
                            n_pts=int(len(s)),
                            p=p,
                            ci=ci,
                            r2=r2,
                            k_max=float(s[ccol].values[-1]),
                        )
                    )

    with open("code/fde_results.json", "w") as f:
        json.dump(dict(results=all_res, fits=fit_rows), f, indent=2)

    with open("fde_rates.tex", "w") as f:
        f.write(
            "\\begin{tabular}{@{}llccccc@{}}\n"
            "\\toprule\n"
            "Problem & Basis & $N$-window ($n$) & Rate $p$ & 95\\% CI & $R^{2}$ & $\\kappa(\\mathbf{A}_{N_{\\max}})$ \\\\\n"
            "\\midrule\n"
        )
        for ci_idx, key in enumerate(("singular", "smooth")):
            plbl = "$t^{1.5}(1-t)$" if key == "singular" else "$\\sin^{2}(\\pi t)$"
            sub = [r for r in fit_rows if r["case"] == key]
            for ri, r in enumerate(sub):
                lbl = plbl if ri == 0 else ""
                f.write(
                    f"{lbl} & {r['basis']} & {r['win']} ({r['n_pts']}) & "
                    f"{r['p']:.2f} & $\\pm${r['ci']:.2f} & {r['r2']:.4f} & "
                    f"{r['k_max']:.2e} \\\\\n"
                )
            if ci_idx == 0:
                f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    print("\nSaved code/fde_singular.csv, code/fde_smooth.csv, code/fde_results.json, fde_rates.tex")


if __name__ == "__main__":
    main()
