"""Exact information rates for uniform data and AN in Gaussian noise.

Received signal (noise-normalised):  y = a*S + b*T + Z,  S, T ~ Uniform[-1, 1] (data, artificial noise), Z ~ N(0, 1).
    J(a)    = I(S; aS + Z)            (no AN)
    I(a, b) = I(S; aS + bT + Z) = h(aS + bT + Z) - h(bT + Z)
The densities have closed forms (uniform or trapezoid convolved with a Gaussian); the entropies are 1-D integrals done
by adaptive quadrature. A cached table on a log1p grid (amplitudes up to 6000) is read through a bicubic spline.
"""
from multiprocessing import Pool
import numpy as np
from scipy.integrate import quad
from scipy.interpolate import RectBivariateSpline
from scipy.special import ndtr, erfcx
from pathlib import Path

H_Z = 0.5 * np.log2(2 * np.pi * np.e)
CACHE = Path(__file__).resolve().parent / 'cache'


def band(y, a):
    """Density of aS + Z: (Phi(y+a) - Phi(y-a)) / (2a), computed stably in the tails."""
    y = np.abs(y)
    return np.where(y > a, ndtr(-(y - a)) - ndtr(-(y + a)), ndtr(y + a) - ndtr(y - a)) / (2 * a)


def _g_neg(t):
    t = np.abs(t)
    return np.exp(-0.5 * t * t) / np.sqrt(2 * np.pi) * (1 - t * np.sqrt(np.pi / 2) * erfcx(t / np.sqrt(2)))


def trap(y, a, b):
    """Density of aS + bT + Z (trapezoid convolved with Gaussian), tail-stable."""
    y = np.abs(np.asarray(y, float)); A, B, m = a + b, abs(a - b), min(a, b)
    L = np.where(y <= B, 2 * m, np.where(y < A, A - y, 0.0))
    tail = _g_neg(y + a + b) - _g_neg(y + a - b) - _g_neg(y - a + b) + _g_neg(y - a - b)
    return (L + tail) / (4 * a * b)


def _entropy(f, pts, tol=1e-10):
    def g(y):
        v = float(f(y)); return -v * np.log2(v) if v > 0 else 0.0
    return 2 * sum(quad(g, lo, hi, epsabs=tol, epsrel=tol, limit=400)[0] for lo, hi in zip(pts[:-1], pts[1:]) if hi > lo)


def J(a):
    if a <= 0: return 0.0
    return _entropy(lambda y: band(y, a), sorted({0.0, a, a + 12.0})) - H_Z


def I(a, b):
    if a <= 0: return 0.0
    if b < 1e-7: return J(a)
    hy = _entropy(lambda y: trap(y, a, b), sorted({0.0, abs(a - b), a + b, a + b + 12.0}))
    return hy - (J(b) + H_Z)


class RateTable:
    def __init__(self, n=301, amax=6000.0, processes=12):
        path = CACHE / f'rate_table_{n}_{amax:g}.npz'
        x = np.linspace(0, np.log1p(amax), n)
        if path.exists():
            t = np.load(path)['table']
        else:
            av = np.expm1(x)
            with Pool(processes) as pool:
                t = np.array(pool.starmap(I, [(ai, bj) for ai in av for bj in av], chunksize=64)).reshape(n, n)
            CACHE.mkdir(exist_ok=True); np.savez(path, x=x, table=t)
        self.amax = amax
        self.spl = RectBivariateSpline(x, x, t, kx=3, ky=3)

    def __call__(self, a, b):
        a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
        if np.any(a > self.amax) or np.any(b > self.amax):
            raise ValueError('amplitude above table range')
        return np.maximum(self.spl.ev(np.log1p(a), np.log1p(b)), 0.0)
