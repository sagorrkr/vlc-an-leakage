"""Example: the code applied to a room that is not in the study.

Defines a room, takes one estimated user position, picks simple data weights and an AN level, and compares the
leakage-law prediction of the user's average rate with the exact mean rate over error draws.
Run:  python src/new_room_example.py
The weights and the AN level are only an illustration, not an optimised design.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import channel as ch
import common as C
import law as lw

C.table()                                                    # load the rate table used by J
ch.ROOMS['MyRoom'] = ch.Room('MyRoom', 4.0, 4.0, 2.8, [(1.0, 1.0), (1.0, 3.0), (3.0, 1.0), (3.0, 3.0)], m=1, fov_deg=70.0)

p_est = (2.1, 1.6)                                          # estimated position of the user (m)
su = C.Setup('MyRoom', p_est)                               # channel, LED power for 500 lx, noise model
em = C.ErrModel(su, 'P5')                                   # position error of 5 cm scale; other cases in C.CONDS
w = np.ones(su.L) / su.L                                    # data weights (illustration)
t = 0.5                                                     # AN level (illustration)

a = su.kB_hat * abs(su.h_hat @ w)
law = float(lw.rate_law(C.J, a, su.kB_hat, t, em.qn, em.wn)[0])
R, lower, upper, ceiling = C.bob_rates(su, w, t, em.draws(256, seed=C.SEED_TEST), N=su.N)

print(f'law prediction of the mean rate      : {law:.3f} bit')
print(f'exact mean rate over 256 error draws : {R.mean():.3f} bit')
print(f'difference                           : {law - R.mean():+.3f} bit')
print(f'rates inside the bounds              : {bool(np.all(R >= lower - 2e-3) and np.all(R <= upper + 2e-3))}')
