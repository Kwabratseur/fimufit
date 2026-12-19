# fimufit — Fast Iterative Multi Fitter

Fit a model written as plain equations to measured time series. Import CSV files from any source
(data loggers, Home Assistant, KNMI weather, spreadsheets), line them up on one time axis, and let
fimufit find the parameters that make the model follow the measurements. Comes with a step-by-step
web interface and still works as a Python library.

![The Fit step: fitted model over measured data](docs/screenshot-fit.png)

## Start it

Pick whichever suits you:

| | How | Needs |
|---|---|---|
| **Ready-made app** | Download `fimufit-windows.zip` / `-macos` / `-linux` from [Releases](https://github.com/Kwabratseur/fimufit/releases), unzip, double-click `fimufit` | nothing |
| **One-click from source** | Download this repository, double-click `start_fimufit_windows.bat` (Windows) or `start_fimufit.command` (macOS), or run `./start_fimufit.sh` (Linux). The first start installs everything. | Python 3.10+ |
| **pip** | `pip install git+https://github.com/Kwabratseur/fimufit` then `fimufit-ui` | Python 3.10+ |
| **Server / NAS** | `docker compose up -d`, open `http://<server>:8765` | Docker |

The browser opens by itself. Projects are saved in `~/fimufit` (change with `--data` or `FIMUFIT_HOME`).
New here? Click **Try it with example data** on the start page. For a ready-made tour of cases and
parameter dependencies, click **Try multi-case example**: it generates a synthetic sun/blind experiment,
then opens **Model** with three connected cases. Fit **U** on the night closed-blind case first, then fit
**G** on the daytime open- and closed-blind cases. In the synthetic data, `Blind = 0` means open and
`Blind = 1` means closed; the known responses are `U = 0.8` and `G = 0.65`. The start page's
**New here? Follow a guided path** checklist plus the expandable tips on each page explain the workflow.
For the complete walkthrough—including combined Predict, data scopes, and export/rerun instructions—see
[the user manual](docs/manual.md).

To share on your network: `fimufit-ui --host 0.0.0.0` with `FIMUFIT_PASSWORD` set (the browser then asks
for a password; any user name works). The Docker setup does this already.

## The six steps

1. **Data** — drop CSV files in. Raw outlier removal is configured at the top for each dataset column; project filters and per-case filters then apply in that order. Separator, decimal comma, junk lines above the header, encoding and the
   time column are detected; Home Assistant history exports (one row per change) are turned into columns;
   KNMI `YYYYMMDD` + `HH` files are understood. Drag columns between rows to decide which file column feeds
   which dataset column, rename rows to the names your model uses, click a column to convert units
   (×0.1, W→kW, …). Everything is merged onto one regular time grid with per-column averaging, gap filling
   (straight line, or hold-last-value for change-only logs) and meter-to-rate conversion. Download the
   merged CSV if you only need that.
   Files that do not line up can be fixed visually: a timeline shows each column's period and where they
   overlap, and in the line-up chart you drag a column sideways to move it in time or up and down to shift
   its values. Exact values, "start together with" another column or a date, and arrow-key nudging are there
   too. The merge time step can be any value.
   No measurements yet? **Generate data** builds input profiles column by column (steps as in
   `ProfileGenerator`, day/night cycles, sun, on/off schedules, ramps, random walks, noise) and can let the
   model calculate a "measured" column from parameters you choose, which gives test data with known answers.
   Generated files can be reopened and edited.
   **Filter rows** keeps only the data you want to model: night time (`Psol = 0`), a temperature range,
   heater-on periods, … Conditions combine with AND; empty (NaN) cells are kept. **Outlier removal**
   (z-score, IQR or robust MAD) drops sensor spikes that would distort the fit. **Cases** take this further:
   each case is a named filter set with its own copy of the model. Fit the simple cases first (e.g. heat
   loss at night), then let later cases inherit those fitted parameters as fixed values (e.g. solar gain
   during the day). Case filters mask the fitting score while simulation continues through the full
   time grid, preserving state continuity across excluded periods; charts still show only matching rows.
2. **Model** — each case has its own annotated equation editor, stacked vertically with a live dependency diagram. One integrated SVG shows the fit-order layers and draws arrows directly between the case models, with inheritance/`&C` labels on the arrows. Use `&C2_name` to reference a parameter or constant from case 2 (case number, underscore, then the variable/constant name).
3. **Test** — run each case with its own starting guesses, graphs, and results; drag sliders to see what each parameter does, choose how much
   data is kept aside for testing.
4. **Fit** — one vertical fit interface per case, with linked parameters highlighted; use global search (differential evolution), least squares, Nelder–Mead, Powell, L-BFGS-B, the
   original mufit Evolver or a grid search, with live progress, a stop button, a warning when a parameter
   ends at the edge of its range, and a sensitivity curve per parameter. Filtered cases simulate through
   the full time grid with their filters masking the score; one-step-ahead fitting remains available for
   forecast-style workflows. **Run all cases** supports
   chronological (one active case) and parallel dependency-aware execution, with the same fit-mode choice;
   dependents wait for fresh dependencies. Sensitivity sweeps use the same case mask as fitting.
5. **Results** — all cases, parameters, intermediate simulations, and input data in one interactive chart; click legend entries to toggle traces.
6. **Predict** — choose one case, the project model, or **All cases · combined**. The data-scope selector distinguishes **Case-filtered data**, **Project-filtered data**, and **Original merged data** (every merged row, including rows removed by filters). Period and input-source labels refer to the selected scope, so “whole selected data” is never confused with the original whole dataset. Combined Predict runs each case with its own model and inputs, merges matching rows into one result, colors the case parts, and reports uncovered/overlapping rows. For every input, choose a period within that scope or generate a profile directly on the page. Period-limited inputs are strict: only the overlap of the requested output period and all input coverage is simulated, disjoint periods give an error, and generated profiles are not extrapolated. Free-running simulation or *n*-steps-ahead forecasts are available, with error figures. Export includes a case-aware Python script that reruns the complete chain and writes per-case CSV results.

## Writing a model

```
# heat flows in kW, dt in seconds
Qtr   = (Tenv - Tobj) * 0.001 / $U      # $U: fitted
Qsol  = Psol * 0.001 * $gsol
Qel   = Pe
dTobj = (Qtr + Qsol + Qel) * dt / $C
Tobj  = Tobj + dTobj                    # own name on the right = previous step: a state
```

* `$name` is fitted, `*name` is a fixed constant you set, other names are data columns, `dt` or earlier equations.
* Equations run top to bottom every step. The equation that has the same name as a data column (here `Tobj`)
  is compared with the measurement.
* `a if cond else b`, `min max abs exp log sqrt sin cos tanh clip step`, `pi`, `sigma_sb` are available.
  Nothing else can be called, so models typed into a hosted instance cannot run arbitrary code.

## As a library

```python
from mufit import MultiFitter

mf = MultiFitter(model=open("model.txt").read())   # or lambdaMap=..., lambdaDict=... as before
mf.dt = 300
mf.loadData(df)                                    # columns named like the model
mf.loadConstants({"U": 0.1, "C": 1000, "gsol": 1})
res = mf.fit("Tobj", method="differential_evolution",
             bounds={"U": [0.005, 1], "C": [100, 2e4], "gsol": [0, 3]}, metric="rmse")
sim = mf.run(err="Tobj")                           # free simulation: dict of arrays
ahead = mf.run(err="Tobj", reset_every=12)         # 12-step-ahead prediction
```

The original API (`Simulate`, `Evolver`, `BulkEvolver`, `BulkError`, `scipyOptimize`, `parameterSearchMap`,
`AnalyzeErrors`, `plotError`, …) still works. `MultiFitter("name")` still stores the best constants in
`name.json`; without a name nothing is written to disk.

CSV cleaning is available on its own too: `mufit.dataprep.inspect`, `to_series` and `merge`.
Data generation: `mufit.profiles.generate(spec)`; `profiles.from_profile(Profile)` turns an old
`ProfileGenerator` dict into a spec with timestamps.

Row filters and outlier removal work on any DataFrame:

```python
from mufit import dataprep as dp

# Keep only night rows (no solar) and drop temperature sensor spikes
filters = [
    {"column": "Psol", "op": "==", "value": 0},
    {"column": "Tenv", "op": "outlier_iqr", "threshold": 1.5},
]
night, info = dp.apply_filters(df, filters)
print(f"kept {info['kept']}, removed {info['removed']}")

# Available operators: < <= > >= == != between outlier_z outlier_iqr outlier_mad
mask = dp.outlier_mask(df["Tenv"], method="outlier_mad", threshold=3.0)
```

## Changes in 0.6.0

* The multi-case example now generates a synthetic sun/blind experiment with alternating open/closed
  daytime responses. Its three cases fit glass `U` at night, then solar `G` for open and closed blinds,
  with `&C1_U`/`&C1_C` dependencies shown directly between models in one integrated SVG.
* Case simulation and fitting preserve the full time grid and mask excluded rows from the score;
  sensitivity sweeps use the same mask. Strict Predict input-source selection is unchanged.
* Predict now offers a combined multi-case result with colored model parts and explicit
  case-filtered, project-filtered, and original-merged data scopes. Individual cases can also run
  on the broader original dataset rather than only their filtered training rows.

## Changes in 0.5.0

* **Row filters** (Data step): keep rows matching conditions (`column < value`, `==`, `between`, …)
  or remove outliers (z-score, IQR, robust MAD). Project-wide filters plus per-case filters.
  `dataprep.apply_filters`, `dataprep.outlier_mask`.
* **Cases**: named subsets of the merged data, each with its own filters and model copy. Cases can
  inherit fitted parameters from other cases they list in `uses`, forming a fit chain (fit the night
  baseline first, then the solar gain). Chain overview endpoint: `GET /api/projects/{id}/cases/chain`.

## Changes in 0.4.0

* Every fit reports standard errors, 95% intervals, the parameter correlation matrix (with a warning above
  0.9) and AIC/BIC (`MultiFitter.uncertainty`, also in `fit()["uncertainty"]`). Gauss-Newton approximation
  from the residual Jacobian; it assumes independent residuals, so intervals are optimistic when residuals
  are autocorrelated.

## Changes in 0.3.0

* Data generator (`mufit.profiles`, **Generate data** in the Data step): step profiles via `ProfileGenerator`,
  day/night cycles, sun, schedules, ramps, random walks and noise on a timestamped axis; optionally the model
  calculates a column from chosen parameters. Generated files keep their profile and can be edited.
* Fix: a model that divides by a parameter crashed the fit when a solver tried 0 (numpy warning inside the
  model sandbox). Such steps now count as a failed simulation.

## Changes in 0.2.0

* Visual line-up editor in the Data step: per-column time shift and value offset by dragging, a coverage
  timeline with the overlap period, align-start, keyboard nudging.
* Per-column time shift (`shift`, seconds) in the column mapping; `dataprep.source_series` and `dataprep.overlap`.
* Any merge time step, and pick the time column by clicking its header in the file preview.
* Data-step edits refresh in place instead of reloading the page.

## Changes in 0.1.0

* Tests pass again (`MultiFitter` no longer requires an `Instance` name), plus new tests that check a fit
  recovers known parameters.
* Much faster simulation: no `pd.concat` per step, no rebuilding dicts per argument, and fitting no longer
  grows `self.error` / `SDF` without limit.
* `scipyOptimize` passes bounds in the same order as the parameters, and `least_squares` now gets residuals
  and correct bounds. It returns the `fit()` result dict.
* `parameterSearchMap` simulates once per combination (was once per parameter per combination) and no longer
  changes the dictionary you pass in.
* No print on import; matplotlib and seaborn are no longer required (only `bulkglassfit.py` uses matplotlib).
* `.gitignore` no longer hides `*.md`, `*.json`, `*.html` and `*.txt`, which would have dropped the UI files.

## Development

```
pip install -e ".[test]"
pytest
python -m mufit.ui                       # UI from the working copy
pyinstaller packaging/fimufit.spec       # standalone app in dist/fimufit
```

Pushing a tag `v*` builds the Windows/macOS/Linux apps and the Docker image (`.github/workflows/release.yml`).
