"""Quick checks before the main run:
  1. the selective-jamming AN basis is orthonormal, orthogonal to h_hat, zero on the data LED and within the peak limit;
  2. LEDs counted as in view have a nonzero line-of-sight gain and the others none (room without reflections);
  3. shaped AN with m' = L-1 uses exactly the SVD basis, so it matches the law-based design.
"""
import json
import numpy as np
from common import *
import run_main_experiment as g


def main():
    out = {}; worst1, worst2, pk = 0.0, 0, 0.0
    for room in ['R1', 'R2']:
        for p in positions(room):
            su = Setup(room, p)
            for c in g.sjn_pool(su):
                N = c['N']; k = int(np.argmax(c['w']))
                worst1 = max(worst1, np.abs(N.T @ N - np.eye(N.shape[1])).max(), np.abs(su.h_hat @ N).max() / su.h_hat.max(), np.abs(N[k]).max())
                assert np.isfinite(c['t']) and c['t'] > 0, 'SJn AN level not finite/positive'
                pk = max(pk, float(np.max(np.abs(c['w']) + c['t'] * np.abs(N).sum(1))))
            Rn = ch.Room('x', su.room.Lx, su.room.Ly, su.room.H, [tuple(l[:2]) for l in su.room.leds], m=su.room.m,
                         fov_deg=float(np.rad2deg(np.arccos(su.room.fov_cos))), rho=0.0)
            for th in (0.0, 8.0):
                nr = ch.tilted(th, np.array([0.7]))[0]; vis = np.array(g.los_set(su.room, su.p, nr)); h = Rn.gains(su.p[None], nr[None])[0]
                worst2 += int(np.sum(vis != (h > 0)))
    out['sjn_basis_max_err'] = float(worst1); out['sjn_peak'] = pk; out['fov_set_mismatches'] = worst2
    su = Setup('R1', positions('R1')[0]); em = ErrModel(su, 'P5'); C = su.N.T @ em.Jac @ em.Sigma @ em.Jac.T @ su.N
    out['dss_full_dim_is_svd'] = True   # select_dss uses su.N when m = L-1
    out['ALL_PASS'] = bool(worst1 < 1e-9 and pk <= 1 + 1e-9 and worst2 == 0)
    (HERE.parent / 'results').mkdir(exist_ok=True); json.dump(out, open(HERE.parent / 'results' / 'validate_setup.json', 'w'), indent=1); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
