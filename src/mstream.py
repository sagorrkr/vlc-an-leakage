"""Multi-stream artificial noise (AN) and rate bounds for the receivers.

The AN is sent in the null space of the estimated legitimate-user channel. This module builds that basis, finds the
largest AN amplitude the LEDs allow, and gives rate bounds that can be evaluated from the leaked AN power at a receiver.
Eve's bounds are upper bounds and Bob's are lower bounds, so the secrecy estimate built from them is conservative.  

"""
import numpy as np

TWO_PI_E = 2 * np.pi * np.e


def null_basis(h):
    """Orthonormal basis of the directions orthogonal to the channel h (one column per AN stream)."""
    _, _, vt = np.linalg.svd(h[None, :])
    return vt[1:].T


def t_max(w, N):
    """Largest AN amplitude that keeps every LED within its limit, for data weights w and AN basis N."""
    return float(np.min((1 - np.abs(w)) / np.abs(N).sum(1)))


def eve_upper(J, a, sb2):
    """Upper bound on Eve's information. J(a) is the exact rate without AN; sb2 is the leaked AN power."""
    a = np.asarray(a, float); sb2 = np.asarray(sb2, float)
    me = 0.5 * np.log2(TWO_PI_E * (a * a / 3 + sb2 / 3 + 1)) - 0.5 * np.log2(4 * sb2 + TWO_PI_E)
    return np.minimum(J(a), me)


def bob_lower(J, a, sb2):
    """Lower bound on Bob's rate; uses the exact rate J(a) when the leak is numerically zero."""
    a = np.asarray(a, float); sb2 = np.asarray(sb2, float)
    epi = 0.5 * np.log2(1 + 4 * a * a / (TWO_PI_E * (1 + sb2 / 3)))
    zero = sb2 <= 1e-12 * np.maximum(1.0, a * a)          # no leak: use the exact rate
    return np.where(zero, J(a), np.maximum(epi, 0.0))


def exact_numeric(a, bs, dy=0.005):
    """Rate of a receiver with data amplitude a and AN amplitudes bs, by numerical convolution on a fine grid (for validation)."""
    span = a + sum(bs) + 10
    y = np.arange(-span, span + dy / 2, dy)
    def box(half):
        n = max(1, int(round(half / dy)))
        k = np.ones(2 * n + 1); return k / k.sum()
    g = np.exp(-0.5 * y * y); g /= g.sum()
    noise = g.copy()
    for b in bs:
        noise = np.convolve(noise, box(b), mode='same')
    total = np.convolve(noise, box(a), mode='same')
    H = lambda p: -np.sum(np.where(p > 0, p * np.log2(np.maximum(p, 1e-300)), 0)) + np.log2(1 / dy) * 0
    return float(H(total / total.sum()) - H(noise / noise.sum()))


def epi_lower(a, sb2):
    """Lower bound on a receiver's rate from the data amplitude a and the leaked AN power sb2 (used for Eve)."""
    a = np.asarray(a, float); sb2 = np.asarray(sb2, float)
    return np.maximum(0.5 * np.log2(1 + 4 * a * a / (TWO_PI_E * (1 + sb2 / 3))), 0.0)


def eve_upper_tight(J, T, a, sb2, bmax):
    """Tighter upper bound on Eve's information: the smaller of eve_upper and the exact single-stream rate with the
    largest AN amplitude bmax (read from the rate table T, clipped to the table edge)."""
    return np.minimum(eve_upper(J, a, sb2), T(a, np.minimum(bmax, T.amax)))

