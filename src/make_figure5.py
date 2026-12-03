
"""Figure 5: the law-based design minus each comparator (mean and outage metrics), with 95% bootstrap intervals.

Run:  python src/make_figure5.py     Writes figures/figure_5_design_comparison (pdf, png, svg).

To reuse it with your own results:
  - Input: JSON files in results/ with per-case scores, in the layout used by run_main_experiment.py (see RES below).
  - Comparators: add or remove entries in OLD (scored from the rows), in CMP (read from a summary file), and in LABEL.
  - Layout: yA and yB set the vertical position of each comparator in panels (a) and (b).
  - Output: the figure file name and format are set in the last block. 
"""
import json, sys
from pathlib import Path
import numpy as np
NR = Path(__file__).resolve().parent; MS = NR
sys.path[:0] = [str(NR)]
import common as cm, run_main_experiment as grun
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
RES = NR.parent / 'results'; rows = json.load(open(RES / 'main_rows.json')); XI = {(o['room'], tuple(o['bob'])): o for o in json.load(open(RES / 'baselines_rows.json'))}
SUM = json.load(open(RES / 'main_summary.json')); EXTRA = ('BF', 'DW50', 'DN'); OUTV = {'DM': 'out', 'SJn': 'out', 'BF': 'out'}
def score_of(r, fam, ver, c, R0, key):
    name = 'D6' if fam == 'D6' else f'{fam}|{ver}|{c}|{R0}'; src = XI[(r['room'], tuple(r['bob']))] if fam in EXTRA else r
    return src['scores'][f'{name}@{c}'][f'{key}_{R0}']
def compare(fam, metric):
    key = 'Smean' if metric == 'mean' else 'Sout'; vd = 'mean' if metric == 'mean' else 'out'; vc = 'mean' if metric == 'mean' else OUTV.get(fam, 'mean')
    cs = [(r['room'], tuple(r['bob']), score_of(r, 'DL', vd, c, R0, key) - score_of(r, fam, vc, c, R0, key)) for r in rows for c in cm.CONDS for R0 in cm.R0S]
    return grun.boot(cs)
OLD = ['D6', 'D0', 'DP', 'DG', 'DM', 'DW50', 'SJn', 'DN', 'BF']
CMP = {f: {m: compare(f, m) for m in ('mean', 'outage')} for f in OLD}
assert abs(CMP['D6']['mean']['mean'] - SUM['reported']['DL_vs_D6_Smean']['mean']) < 1e-9 and abs(CMP['D6']['outage']['mean'] - SUM['reported']['DL_vs_D6_Sout']['mean']) < 1e-9
A = json.load(open(RES / 'backoff_and_split_summary.json')); R3 = json.load(open(RES / 'norm_ball_summary.json'))
CMP['BO'] = {'mean': A['DL_minus_BO0.5_Smean'], 'outage': A['DL_minus_BO0.5_Sout']}
CMP['ZM'] = {'mean': A['DL_minus_ZM_Smean'], 'outage': A['DL_minus_ZM_Sout']}
CMP['NB'] = {'mean': R3['DL_minus_NB0.95_Smean'], 'outage': R3['DL_minus_NB0.95_Sout']}
LABEL = {'D6': 'Least-exposure rule', 'D0': 'Error-blind', 'BO': 'Fixed back-off', 'DP': 'Mean plug-in', 'DG': 'Geometric-mean plug-in', 'DM': 'Monte Carlo',
         'DW50': 'Norm ball, median', 'NB': 'Norm ball, worst case', 'ZM': 'Zhou–McKay split', 'SJn': 'Selective jamming', 'DN': 'Derivative nulling', 'BF': 'No AN'}
BLUE, ORANGE, GREY = '#1f5fbf', '#d95f02', '#666666'
FW, FH = 10.5, 5.2
fig = plt.figure(figsize=(FW, FH)); unit = 0.1045 * 4.2 / FH                 # axes height per unit of y, so row spacing stays the same if FH changes
yA = {'D0': 9.0, 'D6': 8.0, 'BO': 7.0, 'DP': 5.4, 'DG': 4.4, 'DM': 3.4, 'DW50': 2.4, 'NB': 1.4, 'ZM': 0.4}; limA = (-0.5, 9.75)
yB = {'SJn': 2.0, 'DN': 1.0, 'BF': 0.0}; limB = (-0.5, 2.75)
top = 0.93; hA = (limA[1] - limA[0]) * unit; hB = (limB[1] - limB[0]) * unit
axA = fig.add_axes([0.205, top - hA, 0.345, hA]); axB = fig.add_axes([0.725, top - hB, 0.265, hB])
def draw(ax, ys, lim):
    for f, y in ys.items():
        for off, m, col, mk in ((0.16, 'mean', BLUE, 'o'), (-0.16, 'outage', ORANGE, 's')):
            b = CMP[f][m]; ax.errorbar(b['mean'], y + off, xerr=[[b['mean'] - b['ci'][0]], [b['ci'][1] - b['mean']]], fmt=mk, ms=5, color=col, ecolor=col, elinewidth=1.2, capsize=2.5)
    ax.axvline(0, color=GREY, lw=0.9); ax.set_yticks(list(ys.values())); ax.set_yticklabels([LABEL[f] for f in ys], fontsize=9.5); ax.grid(axis='x', alpha=0.25)
    ax.set_ylim(*lim); ax.tick_params(axis='x', labelsize=9); ax.set_xlabel('law-based design minus comparator (bit)', fontsize=9.5)
CLIP = True                     # True: cut panel (a) at XMAX and draw off-scale points as an arrow; False: show the full range
if CLIP:
    keep = CMP['NB']['mean']; CMP['NB']['mean'] = dict(keep, mean=np.nan, ci=[np.nan, np.nan])
draw(axA, yA, limA); draw(axB, yB, limB)
if CLIP:
    CMP['NB']['mean'] = keep; XMAX = 0.27; axA.set_xlim(-0.03, XMAX); y = yA['NB'] + 0.16
    axA.annotate('', xy=(XMAX, y), xytext=(XMAX - 0.035, y), arrowprops=dict(arrowstyle='->', color=BLUE, lw=1.4))
    axA.text(XMAX - 0.04, y + 0.28, f"{keep['mean']:.2f} [{keep['ci'][0]:.2f}, {keep['ci'][1]:.2f}]", color=BLUE, fontsize=8.3, ha='right', va='center')
axA.axhline(6.2, color=GREY, lw=0.7, ls=(0, (4, 3)))
axA.text(0.006, 9.62, 'ignore the error statistics', ha='left', va='top', fontsize=8.3, style='italic', color=GREY)
axA.text(0.006, 6.1, 'use the error statistics', ha='left', va='top', fontsize=8.3, style='italic', color=GREY)
fig.text(0.205, top + 0.02, '(a) comparators that use or ignore the error statistics', fontsize=9.5, ha='left'); fig.text(0.725, top + 0.02, '(b) comparators of another kind', fontsize=9.5, ha='left')
hl = [Line2D([0], [0], marker='o', color=BLUE, lw=1.2, ms=5, label='mean metric'), Line2D([0], [0], marker='s', color=ORANGE, lw=1.2, ms=5, label='outage metric')]
fig.legend(handles=hl, loc='upper left', bbox_to_anchor=(0.72, 0.50), fontsize=9, frameon=False, title='point and 95% bootstrap interval', title_fontsize=8.8, alignment='left')
fig.text(0.725, 0.30, 'positive values: the law-based design is higher', fontsize=8.5, color=GREY, ha='left')
if True:                       # save the figure; set to False to only print the numbers
    (NR.parent / 'figures').mkdir(exist_ok=True)
    for ext in ('pdf', 'png', 'svg'): plt.savefig(NR.parent / 'figures' / f'figure_5_design_comparison.{ext}', dpi=250, bbox_inches='tight')
print({f: (round(CMP[f]['mean']['mean'], 3), round(CMP[f]['outage']['mean'], 3)) for f in CMP})
