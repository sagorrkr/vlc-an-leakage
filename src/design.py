"""AN directions in the null space of the estimated channel (four-LED room).

Amplitudes are in units of the per-LED swing limit (0.3 x DC). Data weights w and the AN direction d must satisfy
|w_i| + |d_i| <= 1 for every LED, and AN is sent as d * T with T uniform on [-1, 1]. The AN lies in the null space of
the estimated channel h_hat (h_hat . d = 0). The vertices of the feasible set |d_i| <= c_i are listed by 16 patterns:
one free coordinate and the signs of the other three, with the first sign fixed because d and -d act the same.
"""
import itertools
import numpy as np

PATTERNS = [(j, (1,) + s) for j in range(4) for s in itertools.product([-1, 1], repeat=2)]


def an_vertex(h, c, k):
    """Vertex k of {d : h.d = 0, |d_i| <= c_i}; None if this pattern is infeasible."""
    j, sg = PATTERNS[k]
    o = [i for i in range(4) if i != j]
    d = np.zeros(4); d[o] = np.array(sg) * c[o]; d[j] = -(d[o] @ h[o]) / h[j]
    return d if abs(d[j]) <= c[j] * (1 + 1e-12) else None


def an_from_estimate(h_hat, c, k):
    """Rebuild AN with pattern k from an estimated channel; scale it down if it would exceed the LED limits."""
    j, sg = PATTERNS[k]
    o = [i for i in range(4) if i != j]
    d = np.zeros(4); d[o] = np.array(sg) * c[o]; d[j] = -(d[o] @ h_hat[o]) / h_hat[j]
    over = np.max(np.abs(d) / np.maximum(c, 1e-15))
    return d / over if over > 1 else d


def signed_grid():
    v = np.array(list(itertools.product([-1, -0.5, 0, 0.5, 1], repeat=4)), float)
    return v[np.abs(v).sum(1) > 0]


def positive_grid():
    v = np.array(list(itertools.product([0, .25, .5, .75, 1], repeat=4)), float)
    return v[v.sum(1) > 0]
