"""Main experiment of the study.  Run:  python src/run_main_experiment.py  (about 17 min on 14 cores)

For each test position it builds the candidate designs (including null-steered selective jamming, a common multi-start
optimiser, an exact-rate Monte Carlo design and shaped AN), scores them with exact rates, evaluates the leakage law and
its validity rule, and checks the accuracy requirement with 2,048 error draws. Rows go to results/main_rows.json.
"""
import json, time
from multiprocessing import Pool
import numpy as np
from common import *

OUT = HERE.parent / 'results'; OUT.mkdir(exist_ok=True)


def _np(o):
    return o.item() if hasattr(o, 'item') else (o.tolist() if hasattr(o, 'tolist') else str(o))


def slim(d):
    return dict(w=np.asarray(d['w']).tolist(), t=float(d['t']), N=None if d.get('N') is None else np.asarray(d['N']).tolist(),
                basis=d.get('basis'), m=d.get('m'), predicted=d.get('predicted'))


# ------------------------------------------------------------------ geometry helpers
def point_geom(su, em, d):
    """Position and receiver normal for an error vector d (same as ErrModel.true_channel)."""
    p = su.p.copy(); nr = ch.UP.copy()
    if em.kind in ('pos', 'joint'): p = su.room.clip(su.p + d[:2])
    if em.kind in ('tilt', 'joint'):
        tau = d[-2:]; th = float(np.linalg.norm(tau))
        if th > 0: nr = ch.tilted(np.rad2deg(th), np.array([np.arctan2(tau[1], tau[0])]))[0]
    return p, nr


def los_set(room, p, nr):
    r = np.array([p[0], p[1], room.rx_h]); v = room.leds - r; d = np.linalg.norm(v, axis=1)
    return tuple(bool(x) for x in ((v @ nr) / d >= room.fov_cos) & (v[:, 2] > 0))


def validity_fov(su, em, w, s_scale=1.0):
    """Validity rule plus field-of-view clearance: the LEDs in view must not change at the +-2 sigma test points."""
    base = validity(su, em, w, s_scale); Sig = s_scale ** 2 * em.Sigma; ev, V = np.linalg.eigh(Sig)
    ref = los_set(su.room, su.p, ch.UP); clear = True
    for i in range(len(ev)):
        if ev[i] <= 0: continue
        for sg in (-1, 1):
            p_, n_ = point_geom(su, em, sg * 2 * np.sqrt(ev[i]) * V[:, i])
            if los_set(su.room, p_, n_) != ref: clear = False
    return dict(base, fov_clear=clear, valid_fov=bool(base['valid'] and clear))


# ------------------------------------------------------------------ new designs
def sjn_pool(su):
    k = int(np.argmin(np.linalg.norm(su.room.leds[:, :2] - su.p, axis=1))); w = np.eye(su.L)[k]
    A = np.vstack([np.eye(su.L)[k], su.h_hat]); _, _, vt = np.linalg.svd(A); Nn = vt[2:].T     # {d: d_k = 0, h^T d = 0}
    rs = np.abs(Nn).sum(1); m = rs > 1e-12; tm = float(np.min((1 - np.abs(w[m])) / rs[m]))   # AN goes on the other LEDs only
    return [dict(w=w, t=kap * tm, N=Nn, basis='SJn', kappa=kap) for kap in [1.0, 0.7, 0.5, 0.35, 0.2, 0.1]]


def scores_svd(su, em, cands, a, Ebar, Rm):
    """Criterion values of DL, DM and D0 for every candidate in the SVD pool (same formulas as select_aware)."""
    kB = su.kB_hat; t = np.array([c['t'] for c in cands]); Rl = rate_q(a, kB, t, em.qs); out = {}
    for R0 in R0S:
        E = Ebar[R0]
        out[('DL', R0)] = np.maximum(Rl - E[:, None], 0) @ em.ws
        out[('DM', R0)] = np.maximum(Rm - E[:, None], 0).mean(1)
        out[('D0', R0)] = np.maximum(np.asarray(J(a), float) - E, 0)
    return out


def multistart(su, em, G5, cands, score, kind, R0, train):
    best = None
    for i in np.argsort(-score)[:8]:
        r = refine_ms(su, em, G5, cands[i], kind, R0, train)
        if best is None or r['predicted'] > best['predicted']: best = r
    return best


def refine_ms(su, em, G5, d, kind, R0, train, steps=(0.1, 0.05, 0.025, 0.0125), max_sweeps=8):
    """Multi-start version of refine(), with a finer last step and more sweeps; used for all three designs."""
    mask = G5.d_est > R0; kB = su.kB_hat
    def crit(w, t):
        eve, _ = eve_up_lo(G5, su, w, t); E = float(eve[mask].max()); a = kB * abs(su.h_hat @ w)
        if kind == 'DL': return float(np.maximum(rate_q([a], kB, [t], em.qs)[0] - E, 0) @ em.ws)
        if kind == 'D0': return max(float(J(a)) - E, 0.0)
        R = mc_rates(su, [dict(w=w, t=t)], train)[0]; return float(np.mean(np.maximum(R - E, 0)))
    w, t = np.array(d['w'], float), float(d['t']); best = crit(w, t)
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
                    t2 = min(t2, tm); v = crit(w2, t2)
                    if v > best + 1e-9: best, w, t, improved = v, w2, t2, True
            if not improved: break
    return dict(w=w, t=t, predicted=best)


def dmx(su, cands, score_dm, Ebar_R0, train, top=50):
    """Monte Carlo design with exact rates: re-rank the best DM candidates by mean secrecy rate on the training draws."""
    idx = np.argsort(-score_dm)[:top]; best, bi = -1.0, None
    for i in idx:
        R, _, _, _ = bob_rates(su, np.asarray(cands[i]['w']), cands[i]['t'], train)
        v = float(np.mean(np.maximum(R - Ebar_R0[i], 0)))
        if v > best: best, bi = v, i
    return dict(cands[bi], predicted=best)


def select_dss(su, em, G5):
    C = su.N.T @ em.Jac @ em.Sigma @ em.Jac.T @ su.N; _, V = np.linalg.eigh(C)
    bases = {m: (su.N @ V[:, :m] if m < su.N.shape[1] else su.N) for m in range(1, su.N.shape[1] + 1)}
    cands = []
    for m, Nb in bases.items(): cands += [dict(c, N=Nb, m=m) for c in pool(su, Nb, f'svd{m}') if c['t'] > 0]
    a, _, _, Eb = summarise(su, cands, G5); t = np.array([c['t'] for c in cands]); mm = np.array([c['m'] for c in cands]); out = {}
    nodes = {m: (em.basis(Nb).qs.copy(), em.ws.copy()) for m, Nb in bases.items()}; em.basis(su.N)
    for R0 in R0S:
        S = np.zeros(len(cands))
        for m, (qs, ws) in nodes.items():
            k = mm == m; S[k] = np.maximum(rate_q(a[k], su.kB_hat, t[k], qs) - Eb[R0][k][:, None], 0) @ ws
        out[('DSs', 'mean', R0)] = pick(cands, S)
    return out


# ------------------------------------------------------------------ task
def position_task(task):
    room, p = task; t0 = time.time(); su = Setup(room, p); G5, G25 = Grid(0.05, su), Grid(0.025, su)
    cands = pool(su); a, ib, keys, Ebar = summarise(su, cands, G5); std = select_standard(cands, ib, keys)
    out = dict(room=room, bob=list(p), designs={'D6': slim(std['D6'])}, scores={}, law={}, prop1={}, timing={})
    ems, tests = {}, {}
    for c in CONDS:
        em = ErrModel(su, c); ems[c] = em; tests[c] = em.draws(N_TEST, SEED_TEST); train = em.draws(N_TRAIN, SEED_TRAIN)
        Rm = mc_rates(su, cands, train); sel = select_aware(su, em, cands, a, Ebar, Rm)
        keep = {k: v for k, v in sel.items() if k[0] in ('DL', 'DM', 'D0', 'DP', 'DG')}
        # null-steered selective jamming
        sj = sjn_pool(su); _, _, _, Ebs = summarise(su, sj, G5); Rs = mc_rates(su, sj, train)
        for R0 in R0S:
            Ssj = np.maximum(Rs - Ebs[R0][:, None], 0); keep[('SJn', 'mean', R0)] = pick(sj, Ssj.mean(1)); keep[('SJn', 'out', R0)] = pick(sj, np.quantile(Ssj, Q_OUT, axis=1))
        # common multi-start optimiser
        sc = scores_svd(su, em, cands, a, Ebar, Rm)
        for R0 in R0S:
            for kind in ('DL', 'DM', 'D0'):
                t1 = time.time(); keep[(kind + '-ms', 'mean', R0)] = multistart(su, em, G5, cands, sc[(kind, R0)], kind, R0, train)
                out['timing'][f'{c}_{kind}-ms_{R0}_s'] = time.time() - t1
        # exact-rate Monte Carlo design (cases P5 and T3)
        if c in ('P5', 'T3'):
            for R0 in R0S:
                t1 = time.time(); keep[('DMx', 'mean', R0)] = dmx(su, cands, sc[('DM', R0)], Ebar[R0], train); out['timing'][f'{c}_DMx_{R0}_s'] = time.time() - t1
        keep.update(select_dss(su, em, G5))
        for (m, met, R0), d in keep.items(): out['designs'][f'{m}|{met}|{c}|{R0}'] = slim(d)
    eves, done = {}, {}
    def eve_of(d):
        k = dkey(d)
        if k not in eves: eves[k] = EveExact(su, G25, d['w'], d['t'], d.get('N'))
        return eves[k]
    for c in CONDS:
        for n, d in out['designs'].items():
            if n != 'D6' and n.split('|')[2] != c: continue
            k = (dkey(d), c)
            if k not in done: done[k] = score(su, [eve_of(d)], d, tests[c])
            out['scores'][f'{n}@{c}'] = done[k]
    for c in CONDS:
        em = ems[c]
        for n in ['D6', f'DL|mean|{c}|1.0', f'DM|mean|{c}|1.0']:
            d = out['designs'][n]; w, t = np.array(d['w']), d['t']
            if t == 0: continue
            aa = su.kB_hat * abs(su.h_hat @ w); law = float(rate_q([aa], su.kB_hat, [t], em.qn)[0] @ em.wn)
            out['law'][f'{n}@{c}'] = dict(law=law, exact=out['scores'][f'{n}@{c}']['bob'], **validity_fov(su, em, w))
    em = ems['P5']; A = su.N.T @ em.Jp; mu_shape = lw.eig_cov(A.T @ A, em.shape); Lc = np.linalg.cholesky(em.shape)
    z = np.random.default_rng([SEED_PROP, 0]).standard_normal((N_PROP, 2))
    for n in ['D6', 'DL|mean|P5|1.0']:
        d = out['designs'][n]; w, t = np.array(d['w']), d['t']
        if t == 0: out['prop1'][n] = dict(skipped='no AN'); continue
        aa = su.kB_hat * abs(su.h_hat @ w); Rn = float(J(aa))
        for drop in (1, 2):
            Rs_ = Rn - drop; s = lw.s_star_cons(aa, su.kB_hat, t, mu_shape, Rs_)
            val = validity_fov(su, em, w, s_scale=s / 0.05) if s > 0 else dict(valid=False, valid_fov=False)
            draws = [(pt, su.gains(pt[None])[0], None) for pt in (su.room.clip(su.p + s * (Lc @ zz)) for zz in z)]
            R, Lb, Ub, C = bob_rates(su, w, t, draws)
            out['prop1'][f'{n}|drop{drop}'] = dict(R_star=Rs_, s_star_cons_m=s, exact_mean=float(R.mean()), se=float(R.std() / np.sqrt(len(R))),
                                                   thm1_viol=int(np.sum((R < Lb - 2e-3) | (R > Ub + 2e-3))), cor1a_viol=int(np.sum(R > C + 2e-3)), **val)
    out['runtime_s'] = time.time() - t0
    return out


# ------------------------------------------------------------------ decisions
def boot(cases, n_boot=10000, seed=7):
    by = {}
    for r, p, d in cases: by.setdefault(r, {}).setdefault(p, []).append(d)
    diffs = np.array([d for _, _, d in cases]); rng = np.random.default_rng(seed); means = []
    for _ in range(n_boot):
        v = []
        for r, P in by.items():
            keys = list(P); pk = rng.integers(len(keys), size=len(keys)); v += [x for k in pk for x in P[keys[k]]]
        means.append(np.mean(v))
    lo, hi = np.percentile(means, [2.5, 97.5]); worse = float(np.mean(diffs < -0.05))
    return dict(mean=float(diffs.mean()), ci=[float(lo), float(hi)], share_worse_005=worse, share_better_005=float(np.mean(diffs > 0.05)),
                share_within_005=float(np.mean(np.abs(diffs) <= 0.05)), n=len(diffs), passed=bool(diffs.mean() > 0 and lo > 0 and worse <= 0.10))


def cases(rows, x, y, metric, conds=tuple(CONDS)):
    out = []
    for r in rows:
        for c in conds:
            for R0 in R0S:
                nx, ny = x.format(c=c, R0=R0), y.format(c=c, R0=R0)
                out.append((r['room'], tuple(r['bob']), r['scores'][f'{nx}@{c}'][f'{metric}_{R0}'] - r['scores'][f'{ny}@{c}'][f'{metric}_{R0}']))
    return out


def decide(rows):
    s = {}; sc = [v for r in rows for v in r['scores'].values()]; p1 = [v for r in rows for v in r['prop1'].values() if 'R_star' in v]
    v1 = sum(v['thm1_viol'] + v['cor1a_viol'] for v in sc) + sum(v['thm1_viol'] + v['cor1a_viol'] for v in p1)
    s['G-T1'] = dict(passed=v1 == 0, violations=v1, n_draws=sum(len(v['bob_draws']) for v in sc) + len(p1) * N_PROP)
    L = [v for r in rows for v in r['law'].values()]; ok = [abs(v['law'] - v['exact']) <= .3 for v in L]; okv = [abs(v['law'] - v['exact']) <= .3 for v in L if v['valid_fov']]
    s['G-T2'] = dict(passed=np.mean(ok) >= .85 and len(okv) > 0 and all(okv), all_within=int(sum(ok)), all_n=len(ok), accepted_within=int(sum(okv)), accepted_n=len(okv),
                     failures_accepted_by_old_rule=int(sum(1 for v in L if v['valid'] and abs(v['law'] - v['exact']) > .3)))
    cert = [v for v in p1 if v.get('valid_fov')]; held = [v['exact_mean'] >= v['R_star'] - .02 for v in cert]
    s['G-T3'] = dict(passed=len(cert) >= .4 * len(p1) and all(held), certified=len(cert), of=len(p1), held=int(sum(held)),
                     min_margin_certified=float(min(v['exact_mean'] - v['R_star'] for v in cert)) if cert else None)
    t4 = {'mean': boot(cases(rows, 'DL|mean|{c}|{R0}', 'SJn|mean|{c}|{R0}', 'Smean')), 'out': boot(cases(rows, 'DL|out|{c}|{R0}', 'SJn|out|{c}|{R0}', 'Sout'))}
    s['G-T4'] = dict(passed=all(v['passed'] for v in t4.values()), **t4)
    a5 = boot(cases(rows, 'DL-ms|mean|{c}|{R0}', 'D0-ms|mean|{c}|{R0}', 'Smean')); b5 = boot(cases(rows, 'DL-ms|mean|{c}|{R0}', 'DM-ms|mean|{c}|{R0}', 'Smean'))
    s['G-T5'] = dict(passed=a5['passed'] and b5['share_within_005'] >= .9, DLms_vs_D0ms=a5, DLms_vs_DMms=b5)
    b6 = boot(cases(rows, 'DL|mean|{c}|{R0}', 'DMx|mean|{c}|{R0}', 'Smean', conds=('P5', 'T3'))); s['G-T6'] = dict(b6, beats=b6['passed'], passed=b6['share_within_005'] >= .9)
    s['G-T7'] = boot(cases(rows, 'DSs|mean|{c}|{R0}', 'DL|mean|{c}|{R0}', 'Smean'))
    rep = {}
    for nm, (x, y, met) in {'DLmean_vs_DP_Sout': ('DL|mean|{c}|{R0}', 'DP|mean|{c}|{R0}', 'Sout'), 'DLout_vs_DP_Sout': ('DL|out|{c}|{R0}', 'DP|mean|{c}|{R0}', 'Sout'),
                            'DMmean_vs_DP_Sout': ('DM|mean|{c}|{R0}', 'DP|mean|{c}|{R0}', 'Sout'), 'DLout_vs_DG_Sout': ('DL|out|{c}|{R0}', 'DG|mean|{c}|{R0}', 'Sout'),
                            'DL_vs_DP_Smean': ('DL|mean|{c}|{R0}', 'DP|mean|{c}|{R0}', 'Smean'), 'DL_vs_DG_Smean': ('DL|mean|{c}|{R0}', 'DG|mean|{c}|{R0}', 'Smean'),
                            'DLms_vs_DP_Smean': ('DL-ms|mean|{c}|{R0}', 'DP|mean|{c}|{R0}', 'Smean'), 'DL_vs_D6_Smean': ('DL|mean|{c}|{R0}', 'D6', 'Smean'),
                            'DL_vs_D6_Sout': ('DL|out|{c}|{R0}', 'D6', 'Sout')}.items():
        rep[nm] = boot(cases(rows, x, y, met))
    s['reported'] = rep
    L_ = [v for r in rows for v in r['law'].values()]
    s['validity_condition_failure_rates'] = dict(kappa=float(np.mean([v['kappa_a'] > .15 for v in L_])), rho=float(np.mean([v['rho_lin'] > 2 for v in L_])),
                                                 wall=float(np.mean([v['wall'] for v in L_])), fov=float(np.mean([not v['fov_clear'] for v in L_])))
    return s


def main():
    t0 = time.time(); table()
    tasks = [(r, p) for r in ['R1', 'R2'] for p in positions(r)]
    with Pool(14) as pl: rows = pl.map(position_task, tasks, chunksize=1)
    json.dump(rows, open(OUT / 'main_rows.json', 'w'), default=_np)
    s = decide(rows); s['runtime_s'] = time.time() - t0
    json.dump(s, open(OUT / 'main_summary.json', 'w'), indent=1, default=_np); print(json.dumps(s, indent=1, default=_np))


if __name__ == '__main__':
    main()
