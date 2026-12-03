"""Exact I(S; aS + sum_j b_j T_j + Z) with S, T_j uniform on [-1, 1] and Z ~ N(0, 1).

The characteristic function sinc(a w) prod_j sinc(b_j w) exp(-w^2/2) is inverted by FFT on a periodic grid wider than
the support. Every density is smoothed by the unit Gaussian, so a step of 0.25 is accurate well beyond 1e-6 bit;
narrow or near-zero streams are handled exactly (sinc -> 1).
"""
import numpy as np


def _ent(f, dy):
    f = f[f > 1e-300]
    return float(-np.sum(f * np.log2(f)) * dy)


def densities(a, bs, dy=0.25, pad=14.0):
    bs = [float(b) for b in bs if b > 0]
    span = float(a) + sum(bs) + pad
    P = 2 * span + 10.0
    N = 1 << int(np.ceil(np.log2(P / dy))); dy = P / N
    w = 2 * np.pi * np.fft.fftfreq(N, d=dy)
    phW = np.exp(-0.5 * w * w)
    for b in bs:
        phW = phW * np.sinc(b * w / np.pi)
    phY = phW * np.sinc(float(a) * w / np.pi)
    fW = np.real(np.fft.ifft(phW)) / dy; fY = np.real(np.fft.ifft(phY)) / dy
    return fY, fW, dy


def mi(a, bs, dy=0.25):
    if a <= 0: return 0.0
    fY, fW, d = densities(a, bs, dy)
    return _ent(fY, d) - _ent(fW, d)
