"""Leakage law, rate bounds and accuracy requirement (see THEORY.md).

- Jacobians of the channel with respect to position (m) and tilt (x and y components of the receiver normal), from
  least-squares fits on rings of small offsets.
- For a Gaussian error delta ~ N(0, Sigma) with 2 or 4 components, the first-order leak is q = delta^T M delta, and
  Bob's rate depends on delta only through q. Weighted nodes (q_n, w_n) for the distribution of q are built once per
  position and error model and reused for every candidate design.
- Bounds of Theorem 1, L(a, v) <= R_B <= U(a, v), the limits of Corollary 1, the averaged ceiling of Corollary 2 and the
  accuracy requirement of Proposition 1.
"""
import numpy as np
from scipy.integrate import quad
import channel as ch

TWO_PI_E = 2 * np.pi * np.e
EULER_GAMMA = 0.5772156649015329


# ---------------------------------------------------------------- Jacobians
def _ring_fit(p, kind, levels, room, n_dir=24):
    phis = 2 * np.pi * np.arange(n_dir) / n_dir; U = np.column_stack([np.cos(phis), np.sin(phis)])
    p = np.asarray(p, float); h0 = room.gains(p[None])[0]; D, Y = [], []
    for L in levels:
        for u, az in zip(U, phis):
            if kind == 'pos':
                h = room.gains((p + L * u)[None])[0]; D.append(L * u)
            else:
                h = room.gains(p[None], ch.tilted(L, np.array([az])))[0]; D.append(np.sin(np.deg2rad(L)) * u)
            Y.append(h - h0)
    return np.linalg.lstsq(np.array(D), np.array(Y), rcond=None)[0].T


def jac_position(p, room, levels=(0.01, 0.02)):
    return _ring_fit(p, 'pos', levels, room)


def jac_tilt(p, room, levels=(1.0, 2.0)):
    return _ring_fit(p, 'tilt', levels, room)


# ---------------------------------------------------------------- distribution of q = delta^T M delta
def eig_cov(M, Sigma):
    """Eigenvalues mu of Sigma^{1/2} M Sigma^{1/2} (q = sum mu_i z_i^2 with z_i iid N(0,1))."""
    w, V = np.linalg.eigh(Sigma); S12 = V @ np.diag(np.sqrt(np.clip(w, 0, None))) @ V.T
    return np.clip(np.linalg.eigvalsh(S12 @ M @ S12), 0.0, None)


def _pair_nodes(m1, m2, n_az=128, n_s=400):
    """Nodes for m1 z1^2 + m2 z2^2: polar rule, u = r^2/2 ~ Exp(1) on log-spaced points."""
    s = np.linspace(-23.0, np.log(40.0), n_s); u = np.exp(s)
    ws = np.exp(s - u); ws[[0, -1]] *= 0.5; ws /= ws.sum()
    phi = 2 * np.pi * (np.arange(n_az) + 0.5) / n_az
    q = 2 * np.outer(u, m1 * np.cos(phi) ** 2 + m2 * np.sin(phi) ** 2)
    return q.ravel(), np.outer(ws, np.full(n_az, 1.0 / n_az)).ravel()


def _compress(q, w, n_bins):
    """Merge nodes into n_bins equal-width bins in ln q (weighted geometric mean inside each bin)."""
    pos = q > 0; q, w = q[pos], w[pos]
    lq = np.log(q); edges = np.linspace(lq.min(), lq.max() + 1e-12, n_bins + 1)
    k = np.clip(np.searchsorted(edges, lq, side='right') - 1, 0, n_bins - 1)
    W = np.bincount(k, w, n_bins); L = np.bincount(k, w * lq, n_bins); m = W > 0
    return np.exp(L[m] / W[m]), W[m] / W[m].sum()


def q_nodes(mu, n_bins=2000):
    """Weighted nodes (q_n, w_n) for q = sum mu_i z_i^2, k = 2 or 4 (deterministic, no Monte Carlo)."""
    mu = np.sort(np.asarray(mu, float))[::-1]
    if not np.any(mu > 0): return np.array([0.0]), np.array([1.0])        # no first-order leak at all
    pair = lambda m1, m2, nb: (np.array([0.0]), np.array([1.0])) if m1 <= 0 and m2 <= 0 else _compress(*_pair_nodes(m1, m2), nb)
    if len(mu) == 2:
        return pair(mu[0], mu[1], n_bins)
    if len(mu) == 4:
        qa, wa = pair(mu[0], mu[2], 500); qb, wb = pair(mu[1], mu[3], 500)
        return _compress(np.add.outer(qa, qb).ravel(), np.outer(wa, wb).ravel(), n_bins)
    raise ValueError('k must be 2 or 4')


def E_ln_q(mu):
    """E ln(sum mu_i z_i^2) by the Frullani integral (Corollary 2); closed form for k = 2."""
    mu = np.asarray(mu, float)
    if len(mu) == 2:
        return 2 * np.log((np.sqrt(mu[0]) + np.sqrt(mu[1])) / 2) + np.log(2) - EULER_GAMMA
    f = lambda s: (np.exp(-s) - np.prod((1 + 2 * mu * s) ** -0.5)) / s
    return quad(f, 0, 1, limit=200)[0] + quad(f, 1, np.inf, limit=200)[0]


# ---------------------------------------------------------------- Bob's rate predictions
def rate_law(J, a, kB, t, qn, wn):
    """Law: E_q[J(a / sqrt(1 + kB^2 t^2 q / 3))]. a, t may be arrays (candidates) -> array."""
    a = np.atleast_1d(np.asarray(a, float)); t = np.broadcast_to(np.asarray(t, float), a.shape)
    x = (kB * t[:, None]) ** 2 * qn[None] / 3.0
    return (np.asarray(J(a[:, None] / np.sqrt(1 + x)), float) @ wn)


def rate_plugin(J, a, kB, t, Eq):
    return np.asarray(J(np.asarray(a, float) / np.sqrt(1 + (kB * np.asarray(t, float)) ** 2 * Eq / 3.0)), float)


# ---------------------------------------------------------------- rate bounds (THEORY.md)
def L_bound(a, v):
    a = np.asarray(a, float); v = np.asarray(v, float)
    return 0.5 * np.log2(1 + 4 * a * a / (TWO_PI_E * (1 + v)))


def U_bound(J, a, v):
    a = np.asarray(a, float); v = np.asarray(v, float)
    me = 0.5 * np.log2(TWO_PI_E * (a * a / 3 + 1 + v)) - 0.5 * np.log2(12 * v + TWO_PI_E)
    return np.minimum(np.asarray(J(a), float), me)


def limit_sandwich(alpha, beta):
    """Corollary 1 (channel units): alpha = |h^T w|, beta_j = t |n_j^T dh|. Returns (lower, upper) in bits."""
    beta = np.asarray(beta, float); q_t2 = np.sum(beta ** 2)
    lo = np.log2(2 * alpha) - 0.5 * np.log2(TWO_PI_E * q_t2 / 3)
    up = np.log2(2 * (alpha + beta.sum())) - 0.5 * np.log2(4 * q_t2)
    return float(lo), float(up)


def ceiling_CL(hw, t, mu):
    """Corollary 2: averaged high-SNR lower ceiling (mu = eig of Sigma^{1/2} M Sigma^{1/2})."""
    return float(np.log2(2 * hw / t) - 0.5 * np.log2(TWO_PI_E / 3) - E_ln_q(mu) / (2 * np.log(2)))


def accuracy_requirement(a, kB, t, mu_shape, R_star, s_max=1.0):
    """Proposition 1: largest scale s with E[L(a, kB^2 t^2 s^2 q/3)] >= R_star (q from the unit-shape law).
    Returns (s_star, s_star_high_snr). Bisection in log s (G is monotone)."""
    qn, wn = q_nodes(mu_shape, 600)
    G = lambda s: float(L_bound(a, (kB * t * s) ** 2 * qn / 3.0) @ wn)
    if G(1e-9) < R_star: return 0.0, 0.0
    lo, hi = 1e-9, s_max
    if G(hi) >= R_star: s_star = hi
    else:
        for _ in range(80):
            mid = np.sqrt(lo * hi)
            lo, hi = (mid, hi) if G(mid) >= R_star else (lo, mid)
        s_star = lo
    hw = a / kB
    s_hi = (2 * hw / t) * 2.0 ** (-R_star) * (TWO_PI_E / 3) ** -0.5 * np.exp(-0.5 * E_ln_q(mu_shape))
    return float(s_star), float(s_hi)


# ---------------------------------------------------------------- conservative accuracy requirement
def q_quantile(qn, wn, p):
    o = np.argsort(qn); c = np.cumsum(wn[o]); return float(qn[o][min(np.searchsorted(c, p), len(c) - 1)])


def E_ln1p(c, mu):
    """E ln(1 + c q), q = sum mu_i z_i^2 (Proposition 1): int_0^inf e^{-u} (1 - prod (1 + 2 c mu_i u)^{-1/2}) du/u."""
    mu = np.asarray(mu, float)
    f = lambda u: np.exp(-u) * (1 - np.prod((1 + 2 * c * mu * u) ** -0.5)) / u
    return quad(f, 0, 1, limit=200)[0] + quad(f, 1, np.inf, limit=200)[0]


def G_cons(a, kB, t, s, mu_shape):
    c = (kB * t * s) ** 2 / 3.0
    return float(0.5 * np.log2(4 * a * a / TWO_PI_E) - E_ln1p(c, mu_shape) / (2 * np.log(2)))


def s_star_cons(a, kB, t, mu_shape, R_star, s_max=1.0):
    """Largest s with G_cons(s) >= R_star (G_cons decreasing in s). Returns 0 if even s -> 0 fails, s_max if never binding."""
    if G_cons(a, kB, t, 1e-9, mu_shape) < R_star: return 0.0
    if G_cons(a, kB, t, s_max, mu_shape) >= R_star: return s_max
    lo, hi = 1e-9, s_max
    for _ in range(60):
        mid = np.sqrt(lo * hi); lo, hi = (mid, hi) if G_cons(a, kB, t, mid, mu_shape) >= R_star else (lo, mid)
    return float(lo)
