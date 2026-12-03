"""Recompute the test decisions of the main experiment from results/main_rows.json.

The first full run saved all rows but stopped in the decision step (a duplicate keyword); this script repeats that step.
"""
import json
from run_main_experiment import decide, OUT, _np
rows = json.load(open(OUT / 'main_rows.json')); s = decide(rows)
json.dump(s, open(OUT / 'main_summary.json', 'w'), indent=1, default=_np); print(json.dumps(s, indent=1, default=_np))
