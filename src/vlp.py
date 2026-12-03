"""CRLB shape of RSS-based VLP positioning (room-aware)."""
import numpy as np
import law as lw

RESP = 0.53


def fim_per_sample(p, p_led, sigma2, room):
    G = RESP * p_led * lw.jac_position(p, room)
    return G.T @ G / sigma2


def crlb_shape(p, p_led, sigma2, room):
    C = np.linalg.inv(fim_per_sample(p, p_led, sigma2, room))
    return 2 * C / np.trace(C), C
