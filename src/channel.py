"""Optical channel for a rectangular room with any LED layout, Lambertian order m and receiver field of view.

The gain is the line-of-sight part plus one bounce off the four walls (reflectivity rho, n x n patches per wall).
LEDs radiate (m+1)/(2 pi) cos^m(phi); the walls are Lambertian reflectors.
"""
import numpy as np

LM_PER_W, RESP = 300.0, 0.53
UP = np.array([0.0, 0.0, 1.0])


class Room:
    def __init__(self, name, Lx, Ly, H, leds_xy, m=1, fov_deg=70.0, rho=0.8, rx_h=0.85, area=1e-4, n_patch=20):
        self.name, self.Lx, self.Ly, self.H, self.m, self.rho, self.rx_h, self.area, self.n = name, Lx, Ly, H, m, rho, rx_h, area, n_patch
        self.leds = np.array([[x, y, H] for x, y in leds_xy], float); self.fov_cos = np.cos(np.deg2rad(fov_deg))
        self._walls = None

    def walls(self):
        if self._walls is None:
            n = self.n; u = (np.arange(n) + .5) / n; P, Nn, A = [], [], []
            for wall, normal in [(0, [1, 0, 0]), (1, [-1, 0, 0]), (2, [0, 1, 0]), (3, [0, -1, 0])]:
                length = self.Ly if wall < 2 else self.Lx
                a, z = np.meshgrid(length * u, self.H * u)
                if wall < 2: p = np.column_stack([np.full(a.size, 0.0 if wall == 0 else self.Lx), a.ravel(), z.ravel()])
                else: p = np.column_stack([a.ravel(), np.full(a.size, 0.0 if wall == 2 else self.Ly), z.ravel()])
                P.append(p); Nn.append(np.tile(normal, (len(p), 1))); A.append(np.full(len(p), length * self.H / n ** 2))
            p, nrm, ar = np.vstack(P), np.vstack(Nn), np.concatenate(A)
            v = self.leds[None] - p[:, None]; d2 = np.sum(v * v, 2); d = np.sqrt(d2)
            first = ((self.m + 1) / (2 * np.pi)) * np.maximum(v[:, :, 2] / d, 0) ** self.m * np.maximum(np.sum(v * nrm[:, None], 2) / d, 0) / d2
            self._walls = (p, nrm, first * self.rho * ar[:, None])
        return self._walls

    def gains(self, xy, normals=None):
        xy = np.atleast_2d(np.asarray(xy, float))
        nr = np.tile(UP, (len(xy), 1)) if normals is None else np.atleast_2d(normals)
        r = np.column_stack([xy, np.full(len(xy), self.rx_h)])
        v = self.leds[None] - r[:, None]; d2 = np.sum(v * v, -1); d = np.sqrt(d2)
        ce, ci = v[:, :, 2] / d, np.einsum('nlk,nk->nl', v, nr) / d
        h = self.area * (self.m + 1) / (2 * np.pi) * ce ** self.m * ci / d2 * (ci >= self.fov_cos)
        p, wn, first = self.walls()
        for st in range(0, len(r), 256):
            rr, nn = r[st:st + 256], nr[st:st + 256]
            vr = rr[:, None] - p[None]; dr2 = np.sum(vr * vr, -1); dr = np.sqrt(dr2)
            dep = np.maximum(np.sum(vr * wn[None], -1) / dr, 0)
            rec = -np.einsum('npk,nk->np', vr, nn) / dr
            h[st:st + 256] += (self.area * dep * np.maximum(rec, 0) / (np.pi * dr2) * (rec >= self.fov_cos)) @ first
        return h

    def grid(self, step):
        cx, cy = np.arange(step / 2, self.Lx, step), np.arange(step / 2, self.Ly, step)
        x, y = np.meshgrid(cx, cy, indexing='ij'); return np.column_stack([x.ravel(), y.ravel()])

    def mean_lux(self, p_led):
        return float(LM_PER_W * np.mean(self.gains(self.grid(0.1)).sum(1) * p_led / self.area))

    def p_led_for_lux(self, lux):
        return lux / self.mean_lux(1.0)

    def clip(self, p):
        return np.array([np.clip(p[0], 0.05, self.Lx - 0.05), np.clip(p[1], 0.05, self.Ly - 0.05)])


ROOMS = {'R1': Room('R1', 5.0, 5.0, 3.0, [(1.5, 1.5), (1.5, 3.5), (3.5, 1.5), (3.5, 3.5)]),
         'R2': Room('R2', 6.0, 4.0, 3.0, [(1.0, 1.0), (3.0, 1.0), (5.0, 1.0), (1.0, 3.0), (3.0, 3.0), (5.0, 3.0)], m=2, fov_deg=60.0)}


def tilted(theta_deg, azimuths):
    t = np.deg2rad(theta_deg)
    return np.column_stack([np.sin(t) * np.cos(azimuths), np.sin(t) * np.sin(azimuths), np.full(len(azimuths), np.cos(t))])


def ambient_current(ambient_lux, area=1e-4, resp=RESP):
    return resp * area * ambient_lux / LM_PER_W


def noise_var(h, p_led, ambient_lux=200.0, B=10e6, sigma_th2=1.65e-14, resp=RESP, q=1.602e-19, i2=0.562, area=1e-4):
    p_rx = h.sum(-1) * p_led
    return sigma_th2 + 2 * q * resp * p_rx * B + 2 * q * ambient_current(ambient_lux, area) * i2 * B


def komine_thermal(B=10e6, T=295.0, G=10.0, eta=1.12e-6, area=1e-4, gamma=1.5, gm=0.03, i2=0.562, i3=0.0868):
    k = 1.380649e-23
    return (8 * np.pi * k * T / G * eta * area * i2 * B ** 2 + 16 * np.pi ** 2 * k * T * gamma / gm * (eta * area) ** 2 * i3 * B ** 3)
