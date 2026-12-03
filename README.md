# Artificial-noise leakage in secure multi-LED visible light communication

Python code for the simulation study "Artificial-Noise Leakage in Secure Multi-LED Visible Light Communication Under Position and Orientation Error". It computes the average rate of the legitimate user when artificial noise leaks because of position and orientation errors, the first-order leakage law, the position-accuracy requirement and the error-aware transmit design, for rectangular rooms with several LEDs.

The saved results and figures, and the code for the additional tests of Section 4.5 and the independent checks, are in a separate data deposit (DOI to be added).

## Files
All code is in `src/`:
- `channel.py`, `rates.py`, `fftref.py`, `mstream.py`, `design.py`, `vlp.py`, `law.py`: channel model, exact rates, AN, positioning error, leakage law and bounds
- `common.py`: error models, candidate designs and scoring shared by the scripts
- `run_main_experiment.py`: the main experiment (about 17 min on 14 cores)
- `check_main_tests.py`: recomputes the test decisions from the saved results
- `validate_setup.py`: quick checks of the setup
- `make_figures.py`, `make_figure5.py`: Figures 1 to 5 from the saved results
- `new_room_example.py`: the code applied to a new room
- `cache/`: precomputed rate table (keep it; without it the code spends many minutes rebuilding it)

`THEORY.md` gives the statements and proofs.

## Use
```bash
pip install -r requirements.txt          # numpy, scipy, matplotlib (tested with Python 3.14, numpy 2.5, scipy 1.18, matplotlib 3.11)
python src/new_room_example.py           # works without the saved results
```
To check the reported results, copy `results/`, `figures/` and `independent_checks/` from the data deposit into this folder, next to `src/`, then run
```bash
python src/validate_setup.py
python src/check_main_tests.py
python src/make_figures.py               # about 6 s
```
To use the code for your own room, define a `channel.Room` and follow `src/new_room_example.py`: `common.Setup` builds the channel, `common.ErrModel` the error model and the leakage law, and `common.bob_rates` the exact rates.

## Licence
MIT, see `LICENSE`.
# vlc-an-leakage
