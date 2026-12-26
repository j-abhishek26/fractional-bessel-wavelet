from pathlib import Path
"""Verification of the analytic Caputo derivative of the dilated wavelet (Reviewer M3(d)).
Psi_nu(t) = t^nu e^{-t} 2F1(nu+1, nu+3/2; 2nu+2; -t) = sum_k d_k t^{nu+k}, |t|<1.
Analytic:  CD^alpha Psi_{nu,a}(x) = a^{-1/2-alpha} sum_k d_k G(nu+k+1)/G(nu+k+1-alpha) t^{nu+k-alpha}, t=x/a<1.
Reference 1: Caputo definition by adaptive quadrature (mpmath), Psi'' by mp.diff.
Reference 2: Gruenwald-Letnikov on a fine grid (numpy), with Psi(0)=Psi'(0)=0 (nu>1).
"""
import time, json, sys
import numpy as np
import mpmath as mp
from scipy.special import gamma, hyp2f1, poch

mp.mp.dps = 30

def dk(nu, K):
    a, b, c = nu + 1, nu + 1.5, 2 * nu + 2
    f = [(-1) ** n * float(poch(a, n) * poch(b, n) / (poch(c, n) * mp.factorial(n))) for n in range(K)]
    e = [(-1) ** n / float(mp.factorial(n)) for n in range(K)]
    return np.array([sum(f[n] * e[k - n] for n in range(k + 1)) for k in range(K)])

def psi_series_check(nu, t, K=60):
    d = dk(nu, K)
    return sum(d[k] * t ** (nu + k) for k in range(K))

def analytic(nu, alpha, a, x, K=60):
    d = dk(nu, K)
    t = x / a
    k = np.arange(K)
    w = np.array([float(mp.gamma(nu + j + 1) / mp.gamma(nu + j + 1 - alpha)) for j in k])
    return a ** (-0.5 - alpha) * np.sum((d * w)[None, :] * t[:, None] ** (nu + k[None, :] - alpha), axis=1)

def psi_mp(nu, a):
    return lambda x: a ** -0.5 * (x / a) ** nu * mp.e ** (-x / a) * mp.hyp2f1(nu + 1, nu + 1.5, 2 * nu + 2, -x / a)

def caputo_quad(nu, alpha, a, x):
    f = psi_mp(nu, a)
    d2 = lambda s: mp.diff(f, s, 2)
    return float(mp.quad(lambda s: (x - s) ** (1 - alpha) * d2(s), [0, x / 2, x]) / mp.gamma(2 - alpha))

def caputo_gl(nu, alpha, a, x, n=200000):
    h = x / n
    s = np.arange(n + 1) * h
    t = s / a
    f = a ** -0.5 * t ** nu * np.exp(-t) * hyp2f1(nu + 1, nu + 1.5, 2 * nu + 2, -t)
    w = np.ones(n + 1)
    for j in range(1, n + 1):
        w[j] = w[j - 1] * (1 - (alpha + 1) / j)
    return float(np.dot(w, f[::-1]) / h ** alpha)

if __name__ == "__main__":
    rows = []
    for nu, alpha, a in [(2.0, 1.5, 2.0), (3.0, 1.5, 2.0), (2.0, 1.2, 1.5), (2.5, 1.8, 3.0)]:
        xs = np.array([0.1, 0.25, 0.5, 0.75, 1.0]) * 1.0
        t0 = time.perf_counter(); an = analytic(nu, alpha, a, xs); t_an = time.perf_counter() - t0
        t0 = time.perf_counter(); qq = np.array([caputo_quad(nu, alpha, a, x) for x in xs]); t_q = time.perf_counter() - t0
        t0 = time.perf_counter(); gl = np.array([caputo_gl(nu, alpha, a, x) for x in xs]); t_gl = time.perf_counter() - t0
        e_q = np.max(np.abs(an - qq) / np.abs(qq)); e_gl = np.max(np.abs(an - gl) / np.abs(gl))
        rows.append(dict(nu=nu, alpha=alpha, a=a, err_quad=e_q, err_gl=e_gl, t_analytic=t_an, t_quad=t_q, t_gl=t_gl))
        print(rows[-1])
    out = Path(__file__).resolve().parent / "caputo_verify.json"
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)
