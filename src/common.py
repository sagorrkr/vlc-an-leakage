"""Shared code for the simulations: rooms and channels, error models, the leakage law, candidate designs and scoring.

Every error-aware design has a mean version and an outage (5% quantile) version. Besides the law-based design (DL),
the module builds the comparators of the study: the error-blind design (D0), the mean and geometric-mean plug-ins
(DP, DG), the norm-ball design (DW50), the Monte Carlo design (DM), beamforming without AN (BF), selective jamming (SJ)
and shaped AN (DSf).
"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import channel as ch, rates as rt, mstream as ms, design as dz, law as lw, vlp, fftref

MU, AMB, LUX = 0.3, 200.0, 500.0
TH = float(ch.komine_thermal())
CONDS = {'P5': ('pos', 0.05), 'P10': ('pos', 0.10), 'T3': ('tilt', 3.0), 'J': ('joint', (0.05, 3.0))}
COND_IDX = {c: i for i, c in enumerate(CONDS)}
R0S = [0.5, 1.0]
ETAS, KAPPAS = [0.2, 0.4, 0.6, 0.8], [1.0, 0.7, 0.5, 0.35, 0.2]
R_KEY, DELTA, Q_OUT = 1.0, 0.01, 0.05
N_TEST, N_TRAIN, SEED_TEST, SEED_TRAIN = 256, 256, 20261403, 20261404
SEED_POS = {'R1': 20261401, 'R2': 20261402}
SEED_PROP, N_PROP, N_POS = 20261405, 2048, 10
_TABLE = None


def table():
    global _TABLE
    if _TABLE is None: _TABLE = rt.RateTable()
    return _TABLE


def J(a):
    return table()(a, 0.0)


def positions(room_name, n=N_POS):
    r = ch.ROOMS[room_name]; rng = np.random.default_rng(SEED_POS[room_name])
    return [tuple(np.round(rng.uniform([0.2, 0.2], [r.Lx - 0.2, r.Ly - 0.2]), 3)) for _ in range(n)]


_PLED = {}


class Setup:
    def __init__(self, room_name, p_est, lux=LUX, th=TH):
        self.room_name = room_name; self.room = ch.ROOMS[room_name]; self.L = len(self.room.leds)
        self.p = np.array(p_est, float); self.th = th
        if (room_name, lux) not in _PLED: _PLED[(room_name, lux)] = self.room.p_led_for_lux(lux)
        self.p_led = _PLED[(room_name, lux)]; self.S = MU * self.p_led
        self.h_hat = self.gains(self.p[None])[0]; self.kB_hat = self.kB(self.h_hat); self.N = ms.null_basis(self.h_hat)

    def gains(self, xy, normals=None):
        return self.room.gains(xy, normals)

    def noise(self, he):
        return ch.noise_var(he, self.p_led, AMB, sigma_th2=self.th)

    def k(self, he):
        return ch.RESP * self.S / np.sqrt(self.noise(he))

    def kB(self, h):
        return float(self.k(h[None])[0])


class Grid:
    def __init__(self, step, su, normal=None):
        self.g = su.room.grid(step); self.step = step
        nr = None if normal is None else np.tile(normal, (len(self.g), 1))
        self.he = su.gains(self.g, nr); self.kE = su.k(self.he); self.d_est = np.linalg.norm(self.g - su.p, axis=1)


# ------------------------------------------------------------------ errors and the law
class ErrModel:
    def __init__(self, su, cond):
        self.su, self.cond = su, cond; kind, lev = CONDS[cond]; self.kind = kind
        self.Jp, self.Jt = lw.jac_position(su.p, su.room), lw.jac_tilt(su.p, su.room)
        self.shape, self.crlb_raw = vlp.crlb_shape(su.p, su.p_led, float(su.noise(su.h_hat[None])[0]), su.room)
        if kind == 'pos': self.Jac, self.Sigma = self.Jp, lev ** 2 * self.shape
        elif kind == 'tilt': self.Jac, self.Sigma = self.Jt, np.deg2rad(lev) ** 2 * np.eye(2)
        else:
            s, tdeg = lev; self.Jac = np.hstack([self.Jp, self.Jt]); self.Sigma = np.zeros((4, 4))
            self.Sigma[:2, :2] = s ** 2 * self.shape; self.Sigma[2:, 2:] = np.deg2rad(tdeg) ** 2 * np.eye(2)
        self.chol = np.linalg.cholesky(self.Sigma + 1e-18 * np.eye(len(self.Sigma)))
        qq, ww = lw.q_nodes(lw.eig_cov(self.Jac.T @ self.Jac, self.Sigma), 2000)
        o = np.argsort(qq); c = np.cumsum(ww[o]); self.eps50 = float(np.sqrt(qq[o][np.searchsorted(c, 0.5)]))
        self.basis(su.N)

    def basis(self, N):
        """Leakage quantities for an AN basis N: nodes of q = ||N^T Jac delta||^2, its mean, geometric mean and 95th percentile."""
        A = N.T @ self.Jac; self.M = A.T @ A; self.mu = lw.eig_cov(self.M, self.Sigma)
        self.qn, self.wn = lw.q_nodes(self.mu, 2000); self.qs, self.ws = lw.q_nodes(self.mu, 400)
        self.Eq = float(self.mu.sum()); self.q95 = lw.q_quantile(self.qn, self.wn, 1 - Q_OUT)
        self.qgeo = float(np.exp(lw.E_ln_q(self.mu))) if np.any(self.mu > 0) else 0.0
        return self

    def draws(self, n, seed):
        rng = np.random.default_rng([seed, COND_IDX[self.cond]])
        return [self.true_channel(d) for d in rng.standard_normal((n, len(self.Sigma))) @ self.chol.T]

    def true_channel(self, d):
        su = self.su; p = su.p.copy(); nr = None
        if self.kind in ('pos', 'joint'): p = su.room.clip(su.p + d[:2])
        if self.kind in ('tilt', 'joint'):
            tau = d[-2:]; th = float(np.linalg.norm(tau))
            if th > 0: nr = ch.tilted(np.rad2deg(th), np.array([np.arctan2(tau[1], tau[0])]))
        return p, su.gains(p[None], nr)[0], d


def exact_I(a, bs):
    return fftref.mi(a, [b for b in bs if b > 0])


def bob_rates(su, w, t, draws, N=None):
    """Bob's exact rate for each error draw, with the bounds of Theorem 1 and the ceiling of Corollary 1(a)."""
    N = su.N if N is None else np.asarray(N); R, Lb, Ub, C = [], [], [], []
    for p, h, d in draws:
        kb = su.kB(h); aB = kb * abs(h @ w); bs = kb * t * np.abs(h @ N) if t > 0 else np.zeros(N.shape[1])
        v = float(np.sum(bs ** 2) / 3)
        R.append(float(J(aB)) if (t == 0 or 3 * v <= 1e-12 * max(1, aB * aB)) else exact_I(aB, list(bs)))
        Lb.append(float(lw.L_bound(aB, v))); Ub.append(float(lw.U_bound(J, aB, v)))
        if t > 0 and v > 0:
            alpha, beta = abs(h @ w), t * np.abs(h @ N); C.append(lw.limit_sandwich(alpha, beta[beta > 0])[1])
        else: C.append(np.inf)
    return np.array(R), np.array(Lb), np.array(Ub), np.array(C)


# ------------------------------------------------------------------ candidate pools
def patterns(su):
    if su.room_name == 'R1': return dz.signed_grid().astype(float)
    L = su.L; d = np.linalg.norm(su.room.leds[:, :2] - su.p, axis=1); o = np.argsort(d); P = [np.eye(L)[k] for k in range(L)]
    for m in (2, 3, 4):
        e = np.zeros(L); e[o[:m]] = 1; P.append(e)
    P.append(su.h_hat / su.h_hat.max()); c = su.h_hat - su.h_hat.mean(); P.append(c / np.abs(c).max())
    import itertools
    for sg in itertools.product([-1, 0, 1], repeat=3):
        if any(sg): e = np.zeros(L); e[o[:3]] = sg; P.append(e)
    P = np.unique(np.round(np.array(P), 12), axis=0); return P[np.abs(P).sum(1) > 0]


def pool(su, N=None, tag='svd'):
    N = su.N if N is None else N; out = []
    for v in patterns(su):
        if tag == 'svd': out.append(dict(w=v, t=0.0, eta=None, kappa=0.0, basis=tag))
        for eta in ETAS:
            w = (1 - eta) * v; tm = ms.t_max(w, N)
            for kap in KAPPAS: out.append(dict(w=w, t=kap * tm, eta=eta, kappa=kap, basis=tag, **({} if tag == 'svd' else {'N': N})))
    return out


def sj_pool(su):
    """Selective jamming: data on the nearest or second-nearest LED at full swing, and independent uniform AN on the
    other LEDs (identity basis, not the null space)."""
    d = np.linalg.norm(su.room.leds[:, :2] - su.p, axis=1); out = []
    for k in np.argsort(d)[:2]:
        w = np.eye(su.L)[k]; Nsj = np.delete(np.eye(su.L), k, axis=1)
        for t in [1.0, 0.7, 0.5, 0.35, 0.2, 0.1]: out.append(dict(w=w, t=t, basis=f'SJ{k}', N=Nsj, kappa=t))
    return out


def eve_up_lo(G, su, w, t, N=None):
    N = su.N if N is None else N; a = G.kE * np.abs(G.he @ w)
    if t == 0:
        e = np.asarray(J(a), float); return e, e
    bvec = G.kE[:, None] * t * np.abs(G.he @ N); sb2 = np.sum(bvec ** 2, 1)
    return ms.eve_upper_tight(J, table(), a, sb2, bvec.max(1)), ms.epi_lower(a, sb2)


def summarise(su, cands, G5):
    a = np.array([su.kB_hat * abs(su.h_hat @ c['w']) for c in cands]); masks = {R0: G5.d_est > R0 for R0 in R0S}
    keys, Ebar = [], {R0: np.zeros(len(cands)) for R0 in R0S}
    for i, c in enumerate(cands):
        eve, _ = eve_up_lo(G5, su, c['w'], c['t'], c.get('N'))
        ib = float(J(a[i])); bad = eve > ib - R_KEY
        rad = float(G5.d_est[bad].max()) if bad.any() else 0.0
        marg = float((ib - R_KEY - eve[~bad]).min()) if (~bad).any() else -1.0
        keys.append((round(rad, 6), int(bad.sum()), -marg))
        for R0 in R0S: Ebar[R0][i] = float(eve[masks[R0]].max())
    return a, np.asarray(J(a), float), keys, Ebar


def select_standard(cands, ib, keys):
    noan = [i for i, c in enumerate(cands) if c['t'] == 0]; floor = 0.5 * max(ib[i] for i in noan)
    an = [i for i, c in enumerate(cands) if c['kappa'] == 1.0 and ib[i] >= floor]
    i4 = min(an, key=lambda i: keys[i]); near = [i for i in an if keys[i][0] <= keys[i4][0] + 0.05]
    i6 = max(near, key=lambda i: ib[i]); return {'D6': cands[i6], 'D4m': cands[i4]}


def rate_q(a, kB, t, q):
    """Bob's rate with a Gaussian leak q (a number or an array of nodes), for an array of candidates."""
    a = np.asarray(a, float)[:, None]; t = np.asarray(t, float)[:, None]; q = np.atleast_1d(q)[None]
    return np.asarray(J(a / np.sqrt(1 + (kB * t) ** 2 * q / 3.0)), float)


def mc_rates(su, cands, train):
    W = np.array([c['w'] for c in cands]); t = np.array([c['t'] for c in cands]); Rm = np.zeros((len(cands), len(train)))
    Ns = [c.get('N', su.N) for c in cands]; same = all(N is su.N for N in Ns)
    for j, (p, h, d) in enumerate(train):
        kb = su.kB(h); ai = kb * np.abs(W @ h)
        lk = np.full(len(cands), np.sum((h @ su.N) ** 2)) if same else np.array([np.sum((h @ N) ** 2) for N in Ns])
        Rm[:, j] = np.asarray(J(ai / np.sqrt(1 + (kb * t) ** 2 * lk / 3.0)), float)
    return Rm


def pick(cands, score):
    i = int(np.argmax(score)); return dict(cands[i], predicted=float(score[i]))


def select_aware(su, em, cands, a, Ebar, Rm):
    """Pick every error-aware design, mean and outage versions, from the SVD-basis pool (including its members without AN)."""
    kB = su.kB_hat; t = np.array([c['t'] for c in cands]); out = {}
    Rl = rate_q(a, kB, t, em.qs); R95 = rate_q(a, kB, t, em.q95)[:, 0]; Rg = rate_q(a, kB, t, em.qgeo)[:, 0]
    Rp = rate_q(a, kB, t, em.Eq)[:, 0]; Rw = rate_q(a, kB, t, em.eps50 ** 2)[:, 0]
    noan = np.array([c['t'] == 0 for c in cands])
    for R0 in R0S:
        E = Ebar[R0]; pos = lambda R: np.maximum(R - E, 0)
        sc = {('DL', 'mean'): np.maximum(Rl - E[:, None], 0) @ em.ws, ('DL', 'out'): pos(R95),
              ('DG', 'mean'): pos(Rg), ('DP', 'mean'): pos(Rp), ('DW50', 'mean'): pos(Rw), ('D0', 'mean'): pos(np.asarray(J(a), float)),
              ('DM', 'mean'): np.maximum(Rm - E[:, None], 0).mean(1), ('DM', 'out'): np.quantile(np.maximum(Rm - E[:, None], 0), Q_OUT, axis=1)}
        sc[('BF', 'mean')] = np.where(noan, sc[('DM', 'mean')], -1.0); sc[('BF', 'out')] = np.where(noan, sc[('DM', 'out')], -1.0)
        for (m, met), s in sc.items(): out[(m, met, R0)] = pick(cands, s)
    return out


def select_sj(su, em, G5, train):
    c = sj_pool(su); a, _, _, Eb = summarise(su, c, G5); Rm = mc_rates(su, c, train); out = {}
    for R0 in R0S:
        S = np.maximum(Rm - Eb[R0][:, None], 0)
        out[('SJ', 'mean', R0)] = pick(c, S.mean(1)); out[('SJ', 'out', R0)] = pick(c, np.quantile(S, Q_OUT, axis=1))
    return out


def select_shaped(su, em, G5):
    """Shaped AN (DSf): the least-leaking directions (m' = 1..L-1) and the full SVD basis, chosen by the law; also
    derivative nulling (DN)."""
    C = su.N.T @ em.Jac @ em.Sigma @ em.Jac.T @ su.N; ev, V = np.linalg.eigh(C)
    bases = {f'eig{m}': su.N @ V[:, :m] for m in range(1, su.N.shape[1] + 1)}; bases['svd'] = su.N
    cands = []
    for tag, Nb in bases.items(): cands += [dict(c, N=Nb, m=Nb.shape[1]) for c in pool(su, Nb, tag) if c['t'] > 0]
    a, ib, _, Eb = summarise(su, cands, G5); t = np.array([c['t'] for c in cands]); tags = np.array([c['basis'] for c in cands])
    nodes = {tag: em.basis(Nb).qs for tag, Nb in bases.items()}; wsn = {tag: em.basis(Nb).ws for tag, Nb in bases.items()}; em.basis(su.N)
    m_dn = max(1, su.N.shape[1] - em.Jac.shape[1]); out = {}
    for R0 in R0S:
        S = np.zeros(len(cands))
        for tag in bases:
            k = tags == tag; S[k] = np.maximum(rate_q(a[k], su.kB_hat, t[k], nodes[tag]) - Eb[R0][k][:, None], 0) @ wsn[tag]
        out[('DSf', 'mean', R0)] = pick(cands, S)
        Sn = np.where(tags == f'eig{m_dn}', np.maximum(ib - Eb[R0], 0), -1.0); out[('DN', 'mean', R0)] = pick(cands, Sn)
    return out


# ------------------------------------------------------------------ continuous refinement (coordinate search)
def refine(su, em, G5, d, kind, R0, train=None, steps=(0.1, 0.05, 0.025), max_sweeps=6):
    """Local search over (w, t) on a design's own criterion: the law for DL, Monte Carlo for DM, error-blind for D0."""
    mask = G5.d_est > R0; kB = su.kB_hat
    def crit(w, t):
        eve, _ = eve_up_lo(G5, su, w, t); E = float(eve[mask].max()); a = kB * abs(su.h_hat @ w)
        if kind == 'DL': return float(np.maximum(rate_q([a], kB, [t], em.qs)[0] - E, 0) @ em.ws)
        if kind == 'D0': return max(float(J(a)) - E, 0.0)
        R = mc_rates(su, [dict(w=w, t=t)], train)[0]; return float(np.mean(np.maximum(R - E, 0)))
    w, t = np.array(d['w'], float), float(d['t']); best = crit(w, t); n_eval = 1
    for st in steps:
        for _ in range(max_sweeps):
            improved = False
            for i in range(su.L + 1):
                for sg in (1, -1):
                    w2, t2 = w.copy(), t
                    if i < su.L: w2[i] = np.clip(w2[i] + sg * st, -1, 1)
                    else: t2 = max(0.0, t + sg * st)
                    tm = ms.t_max(w2, su.N)
                    if tm < 0 or not np.any(w2): continue
                    t2 = min(t2, tm); v = crit(w2, t2); n_eval += 1
                    if v > best + 1e-9: best, w, t, improved = v, w2, t2, True
            if not improved: break
    return dict(w=w, t=t, predicted=best, n_eval=n_eval)


# ------------------------------------------------------------------ Eve, exact (FFT), and scoring
class EveExact:
    def __init__(self, su, G, w, t, N=None):
        self.G, self.w, self.t = G, np.asarray(w, float), float(t); N = su.N if N is None else np.asarray(N)
        self.ae = G.kE * np.abs(G.he @ self.w)
        if t > 0:
            self.bvec = G.kE[:, None] * t * np.abs(G.he @ N); sb2 = np.sum(self.bvec ** 2, 1)
            self.up = ms.eve_upper_tight(J, table(), self.ae, sb2, self.bvec.max(1)); self.lo = ms.epi_lower(self.ae, sb2)
        else:
            self.up = self.lo = np.asarray(J(self.ae), float)
        self.cache = {}

    def exact(self, i):
        if self.t == 0: return float(self.up[i])
        if i not in self.cache: self.cache[i] = exact_I(self.ae[i], list(self.bvec[i]))
        return self.cache[i]

    def region_max(self, mask):
        idx = np.where(mask)[0]
        if len(idx) == 0: return 0.0
        lo_max = self.lo[idx].max(); cand = idx[self.up[idx] >= lo_max - 1e-12]; cand = cand[np.argsort(-self.up[cand])]; best = -np.inf
        for i in cand:
            if self.up[i] <= best: break
            best = max(best, self.exact(i))
        return float(best)


def score(su, eves, d, draws):
    w, t, N = np.asarray(d['w'], float), float(d['t']), d.get('N')
    R, Lb, Ub, C = bob_rates(su, w, t, draws, N)
    out = dict(bob=float(R.mean()), bob_draws=R.tolist(), thm1_viol=int(np.sum((R < Lb - 2e-3) | (R > Ub + 2e-3))),
               cor1a_viol=int(np.sum(R > C + 2e-3)), min_gap_L=float((R - Lb).min()), min_gap_ceiling=float(np.min(C - R)))
    g = eves[0].G.g
    for R0 in R0S:
        Eb = np.array([max(E.region_max(np.linalg.norm(g - p, axis=1) > R0) for E in eves) for p, h, dd in draws])
        S = np.maximum(R - Eb, 0)
        out[f'Ebar_{R0}'] = float(Eb.mean()); out[f'Smean_{R0}'] = float(S.mean()); out[f'Sout_{R0}'] = float(np.quantile(S, Q_OUT))
    return out


def validity(su, em, w, s_scale=1.0):
    """Validity rule at error covariance s_scale^2 * Sigma: kappa_a <= 0.15, rho_lin <= 2 and no wall contact."""
    Sig = s_scale ** 2 * em.Sigma; ka = float(np.sqrt(w @ em.Jac @ Sig @ em.Jac.T @ w) / abs(su.h_hat @ w))
    ev, V = np.linalg.eigh(Sig); rho = 1.0
    for i in range(len(ev)):
        if ev[i] <= 0: continue
        for sg in (-1, 1):
            dl = sg * 2 * np.sqrt(ev[i]) * V[:, i]; p_, h_, _ = em.true_channel(dl)
            lin = float(dl @ em.M @ dl); ex = float(np.sum((h_ @ su.N) ** 2)); r_ = ex / max(lin, 1e-300); rho = max(rho, r_, 1 / max(r_, 1e-300))
    wall = False
    if em.kind in ('pos', 'joint'):
        smax = 2 * np.sqrt(np.linalg.eigvalsh(Sig[:2, :2]).max()); r = su.room
        wall = bool(smax > min(su.p[0], su.p[1], r.Lx - su.p[0], r.Ly - su.p[1]) - 0.05)
    return dict(kappa_a=ka, rho_lin=float(rho), wall=wall, valid=bool(ka <= 0.15 and rho <= 2.0 and not wall))


def twins(su, G):
    cosv = (G.he @ su.h_hat) / (np.linalg.norm(G.he, axis=1) * np.linalg.norm(su.h_hat)); tw = cosv >= 0.999
    return dict(area_m2=float(tw.sum() * G.step ** 2), farthest_m=float(G.d_est[tw].max()) if tw.any() else 0.0)


def dkey(d):
    N = d.get('N'); nk = None if N is None else tuple(np.round(np.asarray(N, float), 9).ravel())
    return (tuple(np.round(np.asarray(d['w'], float), 9)), round(float(d['t']), 12), nk)
