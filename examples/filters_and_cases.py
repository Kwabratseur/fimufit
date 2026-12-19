#!/usr/bin/env python3
"""Example: row filters, outlier removal and cases (issues #11, #12).

Demonstrates the two new features without the web UI:

1. Filter rows by condition (night time: Psol == 0) and remove outliers (sensor spikes).
2. Split data into cases, fit the simple case first, then let a second case
   inherit its fitted parameters (the "chain" from the feature request).

Run with:  python examples/filters_and_cases.py
"""
import numpy as np
import pandas as pd

from mufit import MultiFitter, dataprep as dp, metrics

# ---------------------------------------------------------------------------
# 1. Build synthetic data: a heated room with a few sensor spikes mixed in.
# ---------------------------------------------------------------------------
rng = np.random.default_rng(42)
n = 500
t = pd.date_range("2025-01-01", periods=n, freq="5min")
hours = (t.hour + t.minute / 60).to_numpy()

Tenv = 5 + 5 * np.sin((hours - 9) / 24 * 2 * np.pi) + rng.normal(0, 0.2, n)
Psol = np.where((hours > 8) & (hours < 17), 400 * np.sin((hours - 8) / 9 * np.pi), 0.0)
Pe = np.where((hours > 6) & (hours < 22), 0.5, 0.0)

# Room temperature simulated with known "true" parameters
TRUE_U, TRUE_C, TRUE_GSOL = 0.05, 3000.0, 1.0
Tobj = np.empty(n)
Tobj[0] = 18.0
dt = 300.0
for i in range(n - 1):
    Q = (Tenv[i] - Tobj[i]) * 0.001 / TRUE_U + Psol[i] * 0.001 * TRUE_GSOL + Pe[i]
    Tobj[i + 1] = Tobj[i] + Q * dt / TRUE_C
Tobj += rng.normal(0, 0.02, n)

# Add a few sensor spikes (outliers) to the outdoor temperature
Tenv[100] = 999.0
Tenv[250] = -999.0
Tenv[400] = 500.0

df = pd.DataFrame({"Tenv": Tenv, "Psol": Psol, "Pe": Pe, "Tobj": Tobj}, index=t)

MODEL = """
Qtr   = (Tenv - Tobj) * 0.001 / $U
Qsol  = Psol * 0.001 * $gsol
Qel   = Pe
dTobj = (Qtr + Qsol + Qel) * dt / $C
Tobj  = Tobj + dTobj
"""

# ---------------------------------------------------------------------------
# 2. Issue #12: configurable outlier filter on the input data.
# ---------------------------------------------------------------------------
print("=== Outlier filter (issue #12) ===")
print(f"Raw data: {len(df)} rows, Tenv range [{df['Tenv'].min():.1f}, {df['Tenv'].max():.1f}]")

for method in dp.OUTLIER_METHODS:
    mask = dp.outlier_mask(df["Tenv"], method=method, threshold=3.0 if method != "outlier_iqr" else 1.5)
    print(f"  {method:14s} flags {int(mask.sum())} outliers")

# Apply: remove outliers, keep everything else
clean, info = dp.apply_filters(df, [{"column": "Tenv", "op": "outlier_iqr", "threshold": 1.5}])
print(f"After IQR filter: kept {info['kept']}, removed {info['removed']}")
assert clean["Tenv"].max() < 100, "spikes should be gone"

# ---------------------------------------------------------------------------
# 3. Issue #11: conditional filters + cases with parameter inheritance.
#
# We use the thermal state-space model with one-step-ahead fitting
# (reset_every=1): each prediction starts from the measured state, so
# filtering which rows count toward the score is well-behaved. This standalone
# example demonstrates the lower-level full-grid row_mask API. The web cases
# API instead uses independent filtered datasets and defaults to one-step-ahead
# fitting so it does not integrate across filter gaps.
# ---------------------------------------------------------------------------
print("\n=== Cases with filters and parameter inheritance (issue #11) ===")

# Case A: night time only (Psol == 0), outliers removed.
# With no solar gain, the heat loss parameter U dominates -> fit U and C.
night_filters = [
    {"column": "Psol", "op": "==", "value": 0},
    {"column": "Tenv", "op": "outlier_iqr", "threshold": 1.5},
]
night_mask = dp.filter_mask(df, night_filters)
print(f"Case A 'night': {int(night_mask.sum())} of {len(df)} rows match the filters")

mf_a = MultiFitter(model=MODEL)
mf_a.dt = dt
mf_a.loadData(df.reset_index(drop=True))
mf_a.loadConstants({"U": 0.1, "C": 1000.0, "gsol": 1.0})
mf_a.setSolveList(Array=["U", "C"])
res_a = mf_a.fit("Tobj", method="least_squares",
                 bounds={"U": [0.005, 1.0], "C": [100.0, 20000.0]},
                 reset_every=1, row_mask=night_mask)
print(f"  fitted U={res_a['params']['U']:.4f} (true {TRUE_U}), "
      f"C={res_a['params']['C']:.0f} (true {TRUE_C})")

# Case B: daytime only (Psol > 50). Inherits U and C from case A as fixed
# constants; only gsol (solar gain) is fitted.
day_filters = [
    {"column": "Psol", "op": ">", "value": 50},
    {"column": "Tenv", "op": "outlier_iqr", "threshold": 1.5},
]
day_mask = dp.filter_mask(df, day_filters)
print(f"Case B 'day': {int(day_mask.sum())} of {len(df)} rows match the filters")

inherited = res_a["params"]  # what the cases API passes via "uses"
mf_b = MultiFitter(model=MODEL)
mf_b.dt = dt
mf_b.loadData(df.reset_index(drop=True))
mf_b.loadConstants({**inherited, "gsol": 0.5})
mf_b.setSolveList(Array=["gsol"])  # U and C come from case A
res_b = mf_b.fit("Tobj", method="least_squares", bounds={"gsol": [0.0, 3.0]},
                 reset_every=1, row_mask=day_mask)
print(f"  inherited U={inherited['U']:.4f}, C={inherited['C']:.0f} (fixed)")
print(f"  fitted gsol={res_b['params']['gsol']:.3f} (true {TRUE_GSOL})")

# ---------------------------------------------------------------------------
# 4. Verify: the combined model predicts well in one-step-ahead mode.
# ---------------------------------------------------------------------------
print("\n=== Verification (one-step-ahead prediction on cleaned data) ===")
final_params = {**res_a["params"], **res_b["params"]}
mf = MultiFitter(model=MODEL)
mf.dt = dt
mf.loadData(clean.reset_index(drop=True))
mf.loadConstants(final_params)
sim = mf.run(err="Tobj", reset_every=1)
m = metrics(sim["measured"][1:], sim["Tobj"][1:])
print(f"  RMSE={m['rmse']:.4f}  R2={m['r2']:.4f}  (params: "
      f"U={final_params['U']:.4f}, C={final_params['C']:.0f}, gsol={final_params['gsol']:.3f})")
print(f"  True params: U={TRUE_U}, C={TRUE_C}, gsol={TRUE_GSOL}")
assert m["rmse"] < 0.2, "one-step-ahead prediction should be accurate"
print("\nDone: filters removed the spikes, cases split the data, parameters were inherited.")
