"""Multi-stream artificial noise (AN) and guaranteed rate bounds.

Multi-stream AN: x_AC = w * S + N @ diag(t,t,t) @ U, where N (4x3) is an orthonormal basis of the null space of the
estimated Bob channel h_hat, U = three independent Uniform[-1,1] AN symbols, t >= 0 the AN amplitude. Per-LED limit
(units of the modulation swing):  |w_i| + t * sum_j |N_ij| <= 1   ->   t_max = min_i (1 - |w_i|) / sum_j |N_ij|.

At a receiver with gains h and amplitude factor k (= R * swing / noise std), the data amplitude is a = k |h.w| and the
AN amplitudes are b_j = k t |h.N_j|; only their sum of squares Sb2 = k^2 t^2 ||N^T h||^2 enters the bounds below.

Bounds (noise-normalized; S, T_j uniform on [-1,1]; Z standard Gaussian):
  Eve, upper:  I(S; aS + W + Z) <= min{ J(a),  1/2 log2(2 pi e (a^2/3 + Sb2/3 + 1)) - 1/2 log2(4 Sb2 + 2 pi e) }
               (max-entropy bound on h(aS+W+Z); entropy-power inequality for h(W+Z), using h(b_j T_j) = log2(2 b_j);
                and adding independent noise can only reduce information, so I <= J(a)).
  Bob, lower:  I(S; aS + W + Z) >= 1/2 log2(1 + 4 a^2 / (2 pi e (1 + Sb2/3)))   (EPI with h(aS) = log2(2a), and the
               max-entropy bound h(W+Z) <= 1/2 log2(2 pi e (1 + Sb2/3))); exact J(a) when Sb2 = 0.
Secrecy lower bound = Bob lower - Eve upper. So multi-stream AN is never shown better than it really is.
"""
import numpy as np

TWO_PI_E = 2 * np.pi * np.e


def null_basis(h):
    """Orthonormal basis (4x3) of {d : h.d = 0}."""
    _, _, vt = np.linalg.svd(h[None, :])
    return vt[1:].T


def t_max(w, N):
    return float(np.min((1 - np.abs(w)) / np.abs(N).sum(1)))


def eve_upper(J, a, sb2):
    """Upper bound on Eve's information. J: callable J(a) (exact, no AN)."""
    a = np.asarray(a, float); sb2 = np.asarray(sb2, float)
    me = 0.5 * np.log2(TWO_PI_E * (a * a / 3 + sb2 / 3 + 1)) - 0.5 * np.log2(4 * sb2 + TWO_PI_E)
    return np.minimum(J(a), me)


def bob_lower(J, a, sb2):
    a = np.asarray(a, float); sb2 = np.asarray(sb2, float)
    epi = 0.5 * np.log2(1 + 4 * a * a / (TWO_PI_E * (1 + sb2 / 3)))
    zero = sb2 <= 1e-12 * np.maximum(1.0, a * a)          # numerically zero leak: use the exact J
    return np.where(zero, J(a), np.maximum(epi, 0.0))


def exact_numeric(a, bs, dy=0.005):
    """Exact I(S; aS + sum_j b_j T_j + Z) by numerical convolution on a fine grid (validation only)."""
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
    # differential entropies: H_discrete + log2(dy) (constant cancels in the difference)
    return float(H(total / total.sum()) - H(noise / noise.sum()))


# ---------------- additional functions ----------------
def epi_lower(a, sb2):
    """Lower bound on I(S; aS + W + Z) for W = sum of uniforms with total sum b_j^2 = sb2 (used for Eve)."""
    a = np.asarray(a, float); sb2 = np.asarray(sb2, float)
    return np.maximum(0.5 * np.log2(1 + 4 * a * a / (TWO_PI_E * (1 + sb2 / 3))), 0.0)


def eve_upper_tight(J, T, a, sb2, bmax):
    """Upper bound on Eve's information min{J(a), I(a, b_max), max-entropy/EPI bound}.
    I(a, b_max) is exact for a single stream; removing the other streams can only help Eve (data processing)."""
    # I(a, b) decreases in b, so clipping b to the table edge (6000) keeps this a valid upper bound.
    return np.minimum(eve_upper(J, a, sb2), T(a, np.minimum(bmax, T.amax)))

