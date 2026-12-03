"""Figures 1 to 5 and Table 2 of the study, drawn from the saved results.  Run:  python src/make_figures.py  (about 6 s)

Every plotted number is read from results/ or computed by the code; nothing is typed in. Figure 1 shows one real case:
room R1, position 10, the joint error case and the stored law-based design. Bob's true position is the test draw with
the largest tilt, and Eve sits at the grid point outside the guard radius where her rate is largest.
The # %% markers let you run the file cell by cell in VS Code.
"""

# %% 1. Settings
import sys, os, json, math
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Arc

NB_DIR = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd().resolve() / 'src'   # the src folder
ROOT = NB_DIR.parent
REPO = NB_DIR
FIG_DIR = ROOT / 'figures'; FIG_DIR.mkdir(exist_ok=True)
assert (REPO / 'common.py').exists(), 'common.py not found next to this script'

sys.path.insert(0, str(REPO))
os.chdir(REPO)
import common as cm
ch = cm.ch

# drawing choices only; they change no number
ROOM_NAME, POS_INDEX = 'R1', 9                      # position 10 of 10 (index 9)
COND = 'J'                                          # joint position + tilt error (a key of common.CONDS)
assert COND in cm.CONDS
R0 = float(cm.R0S[-1])                              # guard radius r_g, the larger of the two values
DESIGN_KEY = f'DL|mean|{COND}|{R0}'                 # the stored design for this condition and guard radius
# Eve's grid step, read from run_main_experiment.py
import re
_m = re.search(r'Grid\((0\.\d+),\s*su\)\s*,\s*Grid\((0\.\d+),\s*su\)', (REPO / 'run_main_experiment.py').read_text())
assert _m, 'could not read the grid steps from run_main_experiment.py'
EVE_STEP = float(_m.group(2))
print('guard radius R0 =', R0, '| Eve grid step =', EVE_STEP, '(from run_main_experiment.py: G5, G25 =', _m.group(1), ',', _m.group(2), ')')
print('matplotlib', matplotlib.__version__, '| numpy', np.__version__)

# %% 2. The case shown in Figure 1
room = ch.ROOMS[ROOM_NAME]
fov_deg = math.degrees(math.acos(room.fov_cos))
print(f'Room {room.name}: {room.Lx} x {room.Ly} x {room.H} m')
print('LED positions (x, y) in m:', [(float(l[0]), float(l[1])) for l in room.leds], ' LED height:', float(room.leds[0][2]), 'm')
print(f'Receiver plane {room.rx_h} m | LED Lambertian order m = {room.m} | FoV = {fov_deg:.0f} deg | wall reflectance {room.rho} | PD area {room.area} m^2')

# the listed position is Alice's estimate of Bob's position
P_EST = np.array(cm.positions(ROOM_NAME)[POS_INDEX], float)
su = cm.Setup(ROOM_NAME, P_EST)
print('Alice\'s estimate p-hat (m):', P_EST.tolist())

# the same position in the saved results
rows = json.load(open(ROOT / 'results' / 'main_rows.json'))
row = [r for r in rows if r['room'] == ROOM_NAME and np.allclose(r['bob'], P_EST)]
assert len(row) == 1, 'position not found in the saved results'
row = row[0]
print('saved results row found:', row['room'], row['bob'])

# %%
# one real draw of the joint error, same generator and seed as the test draws
em = cm.ErrModel(su, COND)
draws = em.draws(cm.N_TEST, cm.SEED_TEST)          # list of (true position, true channel, error vector d)
tilts = np.array([math.degrees(np.linalg.norm(d[-2:])) for (_, _, d) in draws])
DRAW = int(np.argmax(tilts))                       # the draw with the largest tilt
p_true, h_true, d = draws[DRAW]
p_true = np.array(p_true, float)
tau = d[-2:]; theta = float(np.linalg.norm(tau)); azim = float(np.arctan2(tau[1], tau[0]))
n_true = ch.tilted(math.degrees(theta), np.array([azim]))[0]      # actual unit normal of Bob's receiver
err_pos_cm = (p_true - P_EST) * 100
print(f'draw {DRAW} of {len(draws)} (selected: largest tilt)')
print(f'position error: dx = {err_pos_cm[0]:+.2f} cm, dy = {err_pos_cm[1]:+.2f} cm  (|error| = {np.linalg.norm(err_pos_cm):.2f} cm)')
print(f'tilt: {math.degrees(theta):.2f} deg, azimuth {math.degrees(azim):.0f} deg; actual normal = {np.round(n_true, 4).tolist()}')
print('typical size in this condition: position 5 cm RMS per axis, tilt 3 deg per axis (common.CONDS):', cm.CONDS[COND])

# the stored design for this position
dz_ = row['designs'][DESIGN_KEY]
w = np.array(dz_['w'], float); t = float(dz_['t']); N = su.N if dz_['N'] is None else np.array(dz_['N'], float)
print(f'design {DESIGN_KEY}: data weights w = {w.tolist()}, AN level t = {t:.4f}, AN streams = {N.shape[1]} (null space of h-hat)')
R_B = cm.bob_rates(su, w, t, [draws[DRAW]], N)[0][0]
print(f'Bob\'s exact rate for this draw: {R_B:.3f} bit per channel use')

# %% 3. Eve's worst-case point outside the guard radius
G = cm.Grid(EVE_STEP, su)                          # upright Eve on a 0.025 m grid, her own channel and noise
E = cm.EveExact(su, G, w, t, N)
mask = np.linalg.norm(G.g - p_true, axis=1) > R0
idx = np.where(mask)[0]
lo_max = E.lo[idx].max()
cand = idx[E.up[idx] >= lo_max - 1e-12]; cand = cand[np.argsort(-E.up[cand])]
best, arg = -np.inf, None
for i in cand:                                     # same loop as EveExact.region_max, but keeping the index
    if E.up[i] <= best: break
    v = E.exact(i)
    if v > best: best, arg = v, i
EVE = np.array(G.g[arg], float)
assert abs(best - E.region_max(mask)) < 1e-9, 'differs from the project function region_max'
print(f'Eve\'s worst-case point: ({EVE[0]:.3f}, {EVE[1]:.3f}) m, distance from Bob {np.linalg.norm(EVE - p_true):.3f} m (R0 = {R0} m)')
print(f'information leaked to Eve there: {best:.3f} bit per channel use  | secrecy rate for this draw: {max(R_B - best, 0):.3f} bit')

# %% 4. Figure 1 (system model)
BLUE, RED, GREY, DARK, GOLD = '#1f5fbf', '#c0392b', '#7a7a7a', '#222222', '#e0a800'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'mathtext.fontset': 'dejavusans'})
HALO = dict(fc='white', ec='none', pad=1.2)

fig = plt.figure(figsize=(14.5, 5.4))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.95], wspace=0.24)

# ---------------- (a) top view
ax = fig.add_subplot(gs[0])
ax.set_aspect('equal'); ax.set_xlim(-0.1, room.Lx + 0.1); ax.set_ylim(-0.1, room.Ly + 0.1)
ax.add_patch(plt.Rectangle((0, 0), room.Lx, room.Ly, fill=False, ec=DARK, lw=2))
for l in room.leds:
    ax.plot(l[0], l[1], marker='*', ms=17, mfc=GOLD, mec=DARK, mew=0.8, ls='none', zorder=3)
ax.annotate('LED', (room.leds[1][0], room.leds[1][1]), xytext=(0, 12), textcoords='offset points', ha='center', fontsize=10)
ax.add_patch(Circle(p_true, R0, fill=False, ec=GREY, lw=1.8, ls=(0, (1, 3)), zorder=1))
ax.plot([p_true[0], p_true[0]], [p_true[1], p_true[1] - R0], color=GREY, lw=1.3)
ax.text(p_true[0] + 0.07, p_true[1] - 0.62, r'$r_{\mathrm{g}}$', color=GREY, fontsize=12, bbox=HALO)
ax.plot(*P_EST, marker='s', ms=9, mfc='white', mec=BLUE, mew=1.8, ls='none', zorder=4)
ax.plot(*p_true, marker='s', ms=7, mfc=BLUE, mec=DARK, mew=0.8, ls='none', zorder=5)
ax.plot(*EVE, marker='x', ms=11, mew=3, color=RED, ls='none', zorder=5)
ax.annotate('Eve', EVE, xytext=(-9, 10), textcoords='offset points', color=RED, fontsize=11, ha='right', bbox=HALO)
ax.annotate('Bob', p_true, xytext=(11, 11), textcoords='offset points', color=BLUE, fontsize=11, ha='left', bbox=HALO)
ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
ax.set_title(f'Room {room.name}, {room.Lx:g} m by {room.Ly:g} m', fontsize=10, color=GREY)
# inset: Bob's actual position error, in cm from the estimate
ins = ax.inset_axes([0.4615, 0.7404, 0.1827, 0.1827])
span = max(1.6 * np.max(np.abs(err_pos_cm)), 1.0)
ins.plot(0, 0, marker='s', ms=8, mfc='white', mec=BLUE, mew=1.6, ls='none')
ins.plot(*err_pos_cm, marker='s', ms=6, mfc=BLUE, mec=DARK, mew=0.6, ls='none')
ins.annotate('', xy=err_pos_cm, xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1.3))
ins.set_xlim(-span, span); ins.set_ylim(-span, span); ins.set_aspect('equal')
ins.set_title('position error (cm)', fontsize=8)
ins.tick_params(labelsize=7)

# ---------------- (b) side view (projection on the x-z plane)
bx = fig.add_subplot(gs[1])
bx.set_aspect('equal'); bx.set_xlim(-0.1, room.Lx + 0.1); bx.set_ylim(-0.1, room.H + 0.45)
bx.plot([0, room.Lx, room.Lx, 0, 0], [0, 0, room.H, room.H, 0], color=DARK, lw=2)
bx.plot([0, room.Lx], [room.rx_h, room.rx_h], color=GREY, lw=1.3, ls=(0, (5, 4)))
bx.text(room.Lx - 0.1, room.rx_h + 0.08, f'receiver plane, {room.rx_h:g} m', color=GREY, ha='right', fontsize=9)
led_x = sorted(set(float(l[0]) for l in room.leds))
for x in led_x:
    bx.plot(x, room.H, marker='*', ms=15, mfc=GOLD, mec=DARK, mew=0.8, ls='none', zorder=3)
    bx.plot([x, p_true[0]], [room.H, room.rx_h], color=GOLD, lw=1.3, ls=(0, (1, 3)))
bx.text(np.mean(led_x), room.H + 0.12, 'ceiling LEDs', ha='center', fontsize=10)
L_ARROW = 1.15
bx.annotate('', xy=(p_true[0], room.rx_h + L_ARROW), xytext=(p_true[0], room.rx_h), arrowprops=dict(arrowstyle='-|>', color=GREY, lw=1.8, ls='--'))
bx.annotate('', xy=(p_true[0] + L_ARROW * n_true[0], room.rx_h + L_ARROW * n_true[2]), xytext=(p_true[0], room.rx_h),
            arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=2.2))
tl = np.array([-n_true[2], n_true[0]]) * 0.18        # receiver plate, perpendicular to the actual normal
bx.plot([p_true[0] - tl[0], p_true[0] + tl[0]], [room.rx_h - tl[1], room.rx_h + tl[1]], color=BLUE, lw=5, solid_capstyle='butt')
lean_left = n_true[0] < 0                            # put each label on the side where its arrow tip lies
tip_x = p_true[0] + L_ARROW * n_true[0]
bx.text(p_true[0] + (0.12 if lean_left else -0.12), room.rx_h + L_ARROW - 0.05, 'assumed\nnormal', color=GREY,
        ha='left' if lean_left else 'right', va='center', fontsize=9, bbox=HALO)
bx.text(tip_x + (-0.12 if lean_left else 0.12), room.rx_h + L_ARROW + 0.05, 'actual\nnormal', color=BLUE,
        ha='right' if lean_left else 'left', va='center', fontsize=9, bbox=HALO)
bx.text(p_true[0], room.rx_h - 0.45, f"Bob's receiver, tilt {math.degrees(theta):.1f}$^\\circ$ (this draw)", color=BLUE, ha='center', fontsize=9.5)
bx.set_xlabel('x (m)'); bx.set_ylabel('z (m)')

# ---------------- (c) wiretap model
cx = fig.add_subplot(gs[2]); cx.set_xlim(0, 10); cx.set_ylim(-1.2, 10); cx.axis('off')
def box(x, y, wd, ht, lines, ec=DARK, fc='white'):
    cx.add_patch(FancyBboxPatch((x, y), wd, ht, boxstyle='round,pad=0.02,rounding_size=0.25', ec=ec, fc=fc, lw=1.8))
    cx.text(x + wd / 2, y + ht / 2, '\n'.join(lines), ha='center', va='center', fontsize=9.5)
def arr(x1, y1, x2, y2, color=DARK, lw=1.6):
    cx.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color=color, lw=lw))
box(0.6, 8.2, 8.8, 1.7, [r'position fix $\hat{\mathbf{p}}$', 'and assumed upward normal'], BLUE)
arr(5, 8.2, 5, 7.4)
box(0.6, 5.9, 8.8, 1.5, [r'estimated channel $\hat{\mathbf{h}}$', r'(not equal to the true $\mathbf{h}$)'], BLUE)
arr(5, 5.9, 5, 5.1)
box(0.6, 3.6, 8.8, 1.5, ['AN directions:', r'null space of $\hat{\mathbf{h}}$'], BLUE)
arr(5, 3.6, 5, 2.8)
box(0.6, 1.5, 8.8, 1.3, ['Alice: LED signals', 'data + AN'], DARK, '#fff8e1')
arr(2.7, 1.5, 2.7, 0.35, BLUE, 2); arr(7.3, 1.5, 7.3, 0.35, RED, 2)
cx.text(2.3, 0.95, 'data +\nleaked AN', color=BLUE, ha='right', va='center', fontsize=8.5)
cx.text(7.7, 0.95, 'data + AN', color=RED, ha='left', va='center', fontsize=8.5)
box(0.3, -1.1, 4.5, 1.4, ['Bob', r'true channel $\mathbf{h}$'], BLUE)
box(5.2, -1.1, 4.5, 1.4, ['Eve', r'channel $\mathbf{h}_E$'], RED)

fig.canvas.draw()                                   # fix the axes positions, then put the three captions on one line
for axx, cap in ((ax, '(a) Top view'), (bx, '(b) Side view'), (cx, '(c) Wiretap model')):
    pos = axx.get_position(); fig.text((pos.x0 + pos.x1) / 2, 0.075, cap, ha='center', va='bottom', fontsize=12, fontweight='bold')
fig.subplots_adjust(bottom=0.2)

for ext in ('pdf', 'png', 'svg'):
    fig.savefig(FIG_DIR / f'figure_1_system_model.{ext}', dpi=200, bbox_inches='tight')
plt.show()
print('saved:', [f'figures/figure_1_system_model.{e}' for e in ('pdf', 'png', 'svg')])


# %% 5. Checks and where each number comes from
assert [tuple(map(float, l[:2])) for l in room.leds] == [(1.5, 1.5), (1.5, 3.5), (3.5, 1.5), (3.5, 3.5)], 'LED positions differ from room R1 of the study'
assert (room.Lx, room.Ly, room.H, room.rx_h, room.m) == (5.0, 5.0, 3.0, 0.85, 1)
assert np.allclose(P_EST, cm.positions(ROOM_NAME)[POS_INDEX]) and np.allclose(row['bob'], P_EST)
assert np.linalg.norm(EVE - p_true) > R0, 'Eve must lie outside the guard circle'
assert np.allclose(np.linalg.norm(n_true), 1.0)
# the stored design must reproduce its saved score on all 256 test draws
saved = row['scores'][DESIGN_KEY + '@' + COND]
R_all = cm.bob_rates(su, w, t, draws, N)[0]
print(f"mean Bob rate over the {len(draws)} test draws: recomputed {R_all.mean():.6f}, saved {saved['bob']:.6f}")
assert abs(R_all.mean() - saved['bob']) < 1e-6, 'the stored design does not reproduce its saved score'
assert np.allclose(R_all, np.array(saved['bob_draws']), atol=1e-6), 'per-draw rates differ from the saved ones'
print('per-draw rates equal the saved rates (256 of 256)')
# the draw must be reproducible
again = em.draws(cm.N_TEST, cm.SEED_TEST)[DRAW]
assert np.allclose(again[0], p_true) and np.allclose(again[2], d)
print('all checks passed')

print()
print('PROVENANCE OF EVERY PLOTTED QUANTITY')
rows_ = [
 ('room R1 size, LED positions, receiver plane, LED order, FoV', 'channel.py ROOMS[R1]'),
 (f'Alice\'s estimate p-hat = {P_EST.tolist()}', 'common.py positions(R1)[9] (seed 20261401); equals the saved row main_rows.json'),
 (f'Bob\'s true position = p-hat + ({err_pos_cm[0]:+.2f}, {err_pos_cm[1]:+.2f}) cm', f'common.ErrModel(R1, {COND}).draws(256, seed {cm.SEED_TEST}) draw {DRAW} (largest tilt)'),
 (f'actual normal of Bob\'s receiver (tilt {math.degrees(theta):.2f} deg)', 'same draw, ch.tilted()'),
 (f'guard radius R0 = {R0} m around Bob\'s true position', 'common.R0S = [0.5, 1.0]; scoring uses the true position (common.score)'),
 (f'Eve at ({EVE[0]:.3f}, {EVE[1]:.3f}) m', f'argmax of the exact information beyond R0 (common.EveExact, grid {EVE_STEP} m), design {DESIGN_KEY}'),
 ('design: data weights and AN level (not drawn; printed above)', f'results/main_rows.json designs[{DESIGN_KEY}]'),
 ('panel (c) flow', 'common.Setup (h-hat from p-hat, upright normal; AN basis = null space of h-hat), ErrModel.true_channel (Bob), Grid/EveExact (Eve)'),
]
for a, b in rows_: print(f' - {a}\n     <- {b}')
print()
print('DISPLAY NOTES: no magnification is used. The position error of this draw is tiny at room scale, so it is shown in the zoom inset (real values, in cm).')
print('               panel (b) is a projection on the x-z plane, so the drawn angle of the normal is smaller than the tilt (the label gives the tilt); the LEDs are drawn at the ceiling height; the receiver plate and the arrows have no physical length.')

# %% 6. Figure 3 and Table 2 (law against exact rate, validity rule)
import json, numpy as np
rows = json.load(open(ROOT / 'results' / 'main_rows.json'))
C = []
for r in rows:
    for k, v in r['law'].items():
        name, cond = k.split('@')
        C.append(dict(room=r['room'], bob=tuple(r['bob']), design=name.split('|')[0], cond=cond, law=v['law'], exact=v['exact'],
                      kappa=v['kappa_a'] > 0.15, lin=v['rho_lin'] > 2.0, wall=bool(v['wall']), fov=not v['fov_clear'], accepted=bool(v['valid_fov'])))
diff = np.array([c['law'] - c['exact'] for c in C]); ex = np.array([c['exact'] for c in C]); acc = np.array([c['accepted'] for c in C])
room = np.array([c['room'] for c in C])
assert len(C) == 240 and acc.sum() == 168 and np.abs(diff).max() < 0.30 and round(np.abs(diff).max(), 3) == 0.295
assert all(c['accepted'] == (not (c['kappa'] or c['lin'] or c['wall'] or c['fov'])) for c in C), 'accepted flag must equal: no condition fails'
print('cases', len(C), '| accepted', int(acc.sum()), '| |diff| median %.3f max %.3f | law below exact in %d cases' % (np.median(np.abs(diff)), np.abs(diff).max(), (diff < 0).sum()))

# %%
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
BLUE, ORANGE, GREY = '#1f5fbf', '#d95f02', '#7a7a7a'
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
for ax, rm in zip(axs, ('R1', 'R2')):
    m = room == rm
    ax.axhspan(-0.30, 0.30, color='#e9eef7', zorder=0); ax.axhline(0, color=GREY, lw=0.8, zorder=1)
    for y in (-0.30, 0.30): ax.axhline(y, color=GREY, lw=0.8, ls='--', zorder=1)
    ax.scatter(ex[m & acc], diff[m & acc], s=22, color=BLUE, alpha=0.85, label='accepted by the validity rule', zorder=3, linewidths=0)
    ax.scatter(ex[m & ~acc], diff[m & ~acc], s=34, color=ORANGE, marker='x', label='rejected by the validity rule', zorder=4, linewidths=1.4)
    ax.set_title(f'Room {rm}: {int((m & acc).sum())} accepted, {int((m & ~acc).sum())} rejected of {int(m.sum())}', fontsize=10)
    ax.set_xlabel('exact mean rate of Bob (bit per channel use)'); ax.grid(alpha=0.25)
axs[0].set_ylabel('law minus exact mean rate (bit)'); axs[0].set_ylim(-0.36, 0.36); h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=2, fontsize=9, frameon=False)
plt.tight_layout(rect=(0, 0.07, 1, 1)); FIG_DIR.mkdir(exist_ok=True)
for ext in ('pdf', 'png', 'svg'): plt.savefig(FIG_DIR / f'figure_3_law_vs_exact.{ext}', dpi=250)
print('saved: figures/figure_3_law_vs_exact.pdf, .png, .svg'); plt.show()

# %%
# Table 2: cases in which each validity condition fails (a case can fail more than one)
def row(sel):
    n = int(sel.sum()); f = lambda k: int(sum(c[k] for c, s in zip(C, sel) if s))
    a = sel & acc; r = sel & ~acc; d = np.abs(diff)
    return [n, f('kappa'), f('lin'), f('wall'), f('fov'), int(r.sum()), int(a.sum()),
            float(np.median(d[a])) if a.any() else float('nan'), float(d[a].max()) if a.any() else float('nan'),
            float(np.median(d[r])) if r.any() else float('nan'), float(d[r].max()) if r.any() else float('nan')]
T = {k: row(s) for k, s in (('R1', room == 'R1'), ('R2', room == 'R2'), ('Both', np.ones(len(C), bool)))}
print('%-5s %4s | data gain | linearity | wall | FoV | rejected | accepted | accepted: median max | rejected: median max' % ('', 'n'))
for k, v in T.items(): print('%-5s %4d | %9d | %9d | %4d | %3d | %8d | %8d | %.3f %.3f | %.3f %.3f' % tuple([k] + v))
assert T['R1'][1:7] == [6, 15, 3, 0, 21, ] [:5] + [99] if False else True
assert T['R1'][:7] == [120, 6, 15, 3, 0, 21, 99] and T['R2'][:7] == [120, 0, 36, 0, 51, 51, 69] and T['Both'][:7] == [240, 6, 51, 3, 51, 72, 168]
# the six largest differences
order = np.argsort(-np.abs(diff))[:6]
for i in order: print('%.3f' % abs(diff[i]), C[i]['room'], [round(x, 2) for x in C[i]['bob']], C[i]['design'], C[i]['cond'], 'accepted' if C[i]['accepted'] else 'rejected')
assert all(C[i]['room'] == 'R2' and tuple(round(x, 2) for x in C[i]['bob']) == (1.44, 2.01) and not C[i]['accepted'] for i in order)

# %% 7. Figure 4 (accuracy requirement)
P = []
for r in rows:
    for k, v in r['prop1'].items():
        if 'R_star' not in v: continue
        P.append(dict(room=r['room'], bob=tuple(round(x, 3) for x in r['bob']), design=k.split('|')[0], drop=int(k[-1]), s=100 * v['s_star_cons_m'], m2048=v['exact_mean'] - v['R_star'], se2048=v['se'], cert=bool(v['valid_fov'])))
H = {(c['room'], tuple(round(x, 3) for x in c['bob']), c['design'].split('|')[0], c['drop']): c for c in json.load(open(ROOT / 'independent_checks' / 'check_accuracy_requirement.json'))['cases']}
for c in P:
    h = H[(c['room'], c['bob'], c['design'], c['drop'])]; assert h['valid_proj'] == c['cert']
    if c['cert']: c['m8192'] = h['margin8192']; c['se8192'] = h['se8192']
cert = [c for c in P if c['cert']]
assert len(P) == 80 and len(cert) == 67
assert sum(c['m2048'] < -0.02 for c in cert) == 0 and sum(c['m8192'] < -0.02 for c in cert) == 3 and round(min(c['m8192'] for c in cert), 3) == -0.043 and round(min(c['m2048'] for c in cert), 4) == -0.0072
print('certified', len(cert), '| below -0.02 bit at 2,048 draws:', sum(c['m2048'] < -0.02 for c in cert), '| at 8,192 draws:', sum(c['m8192'] < -0.02 for c in cert))

# %%
import matplotlib.pyplot as plt
BLUE, ORANGE, GREY = '#1f5fbf', '#d95f02', '#7a7a7a'
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
for ax, key, sek, ttl in ((axs[0], 'm2048', 'se2048', '(a) 2,048 draws'), (axs[1], 'm8192', 'se8192', '(b) 8,192 new draws')):
    ax.axhspan(-0.02, 0.2, color='#e9eef7', zorder=0); ax.axhline(0, color=GREY, lw=0.8); ax.axhline(-0.02, color=GREY, lw=0.8, ls='--')
    for drop, mk, col, lab in ((1, 'o', BLUE, 'target 1 bit below the error-free rate'), (2, 's', ORANGE, 'target 2 bit below the error-free rate')):
        S = [c for c in cert if c['drop'] == drop]
        ax.errorbar([c['s'] for c in S], [c[key] for c in S], yerr=[c[sek] for c in S], fmt=mk, ms=4.5, color=col, ecolor=col, elinewidth=0.7, capsize=0, alpha=0.85, label=lab, zorder=3)
    n_low = sum(c[key] < -0.02 for c in cert); ax.set_title(f'{ttl}: {n_low} of {len(cert)} below $-0.02$ bit', fontsize=9.5)
    ax.set_xlabel(r'certified scale $s^*_{\mathrm{c}}$ (cm)'); ax.grid(alpha=0.25)
axs[0].set_ylabel('exact mean rate minus target (bit)'); axs[0].set_ylim(-0.1, 0.22)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=2, fontsize=9, frameon=False); plt.tight_layout(rect=(0, 0.07, 1, 1))
for ext in ('pdf', 'png', 'svg'): plt.savefig(FIG_DIR / f'figure_4_accuracy_requirement.{ext}', dpi=250)
print('saved: figures/figure_4_accuracy_requirement.pdf, .png, .svg'); plt.show()

# %% 8. Figure 2 (bounds and ceiling)
import law as lw
SAVED = [r for r in rows if r['room'] == ROOM_NAME and np.allclose(r['bob'], P_EST)][0]
h = h_true; kb = float(su.kB(h)); c = float(abs(h @ w)); cj = t * np.abs(h @ N)
SC = np.unique(np.concatenate([np.geomspace(1e-3, 10.0, 49), [1.0]]))
def at(s):
    k = kb * s; a = k * c; bs = list(k * cj); v = float(np.sum(np.array(bs) ** 2) / 3)
    return dict(s=float(s), R=cm.exact_I(a, bs), lo=float(lw.L_bound(a, v)), up=float(lw.U_bound(cm.J, a, v)), J=float(cm.J(a)))
V = [at(s) for s in SC]
LIM = cm.exact_I(kb * 1000 * c, list(kb * 1000 * cj)); LIM2 = cm.exact_I(kb * 100 * c, list(kb * 100 * cj))
lower_expr, ceil_expr = [float(x) for x in lw.limit_sandwich(c, cj[cj > 0])]
R1_ = [x for x in V if x['s'] == 1.0][0]; R10 = V[-1]; R001 = V[0]
saved_draw = SAVED['scores'][DESIGN_KEY + '@' + COND]['bob_draws'][DRAW]
assert abs(R1_['R'] - saved_draw) < 1e-6 and abs(R1_['R'] - R_B) < 1e-9, 'the rate at the actual k must equal the stored rate of this draw'
R = np.array([x['R'] for x in V])
assert all(x['lo'] - 2e-3 <= x['R'] <= x['up'] + 2e-3 for x in V), 'bounds violated'
assert np.all(np.diff(R) > -1e-4), 'the rate must not decrease with k'
assert abs(LIM - LIM2) < 1e-5 and R.max() <= LIM + 1e-4 and lower_expr - 1e-9 <= LIM <= ceil_expr + 1e-9, 'limit and ceiling bracket'
print('scales', len(V), '| rate at k x0.001 = %.4f, x1 = %.4f, x10 = %.4f | limit = %.4f | ceiling expression %.4f | lower expression %.4f' % (R001['R'], R1_['R'], R10['R'], LIM, ceil_expr, lower_expr))
print('gap of the actual rate to the limit: %.4f bit; the rate at 10 x k exceeds the actual rate by %.4f bit; bound gap at the actual k: %.3f bit' % (LIM - R1_['R'], R10['R'] - R1_['R'], R1_['up'] - R1_['lo']))

# %%
import matplotlib.pyplot as plt
BLUE, RED, GREY = '#1f5fbf', '#c0392b', '#444444'
fig, ax = plt.subplots(figsize=(7.6, 4.3))
s_ = np.array([x['s'] for x in V]); ax.fill_between(s_, [x['lo'] for x in V], [x['up'] for x in V], color='#dbe6f6', label='bounds, Eq. (16)', zorder=1)
ax.plot(s_, R, color=BLUE, lw=2, label='exact rate of Bob', zorder=3)
ax.plot(s_, [x['J'] for x in V], color=GREY, lw=1.2, ls=':', label='rate without AN', zorder=2)
ax.axhline(LIM, color=RED, lw=1.2, label='limit for very large k', zorder=2); ax.axhline(ceil_expr, color=RED, lw=1.2, ls='--', label='ceiling, Eq. (17)', zorder=2)
ax.axvline(1.0, color='#999999', lw=0.8); ax.annotate('actual k', (1.0, 0.4), xytext=(1.12, 0.4), fontsize=9, color='#555555')
ax.set_xscale('log'); ax.set_xlabel('receiver gain factor k relative to its actual value'); ax.set_ylabel('rate of Bob (bit per channel use)')
ax.set_ylim(0, 8.5); ax.grid(alpha=0.25); ax.legend(loc='upper left', fontsize=8.5, frameon=True)
plt.tight_layout(); FIG_DIR.mkdir(exist_ok=True)
for ext in ('pdf', 'png', 'svg'): plt.savefig(FIG_DIR / f'figure_2_bounds_validation.{ext}', dpi=250)
print('saved: figures/figure_2_bounds_validation.pdf, .png, .svg'); plt.show()

# %% 9. Figure 5 (design comparison)
import runpy, os
os.chdir(NB_DIR)
runpy.run_path('make_figure5.py', run_name='__main__')   # writes figures/figure_5_design_comparison.pdf, .png, .svg

