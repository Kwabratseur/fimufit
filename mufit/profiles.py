"""! @brief Generate input profiles and synthetic measurements.

A spec describes a time axis and one shape per column:

    spec = {
        "start": "2025-01-06 00:00", "interval": 300, "length": 2016, "seed": 1,
        "columns": [
            {"name": "Tenv", "kind": "daily", "mean": 4, "amplitude": 4, "peak_hour": 15, "noise": 0.2},
            {"name": "Psol", "kind": "sun", "peak": 400, "sunrise": 8, "sunset": 16.5},
            {"name": "Pe",   "kind": "schedule", "on": 1.2, "off": 0, "from_hour": 7, "to_hour": 22},
            {"name": "Pset", "kind": "steps", "steps": [[700, 10], [200, 20], [0, 60], [700, 100]]},
        ],
        "simulate": {"model": "...", "params": {"U": 0.05}, "target": "Tobj", "initial": 18, "noise": 0.03},
    }

Kinds:
* ``steps``     value held until a row number: [[value, until_row], ...], the ProfileGenerator format
* ``constant``  one value
* ``ramp``      straight line from ``start_value`` to ``end_value``
* ``daily``     24 h sine wave: ``mean``, ``amplitude``, ``peak_hour``
* ``sun``       positive half sine between ``sunrise`` and ``sunset`` hours with ``peak``
* ``schedule``  ``on`` between ``from_hour`` and ``to_hour`` every day, ``off`` otherwise
* ``random``    random walk around ``mean`` with step size ``step`` (bounded by ``min``/``max`` when given)

Every column can add gaussian ``noise`` (standard deviation). With ``simulate``, the model is run on the
generated inputs with the given parameters and its output column is added: test data with known answers.
"""
import numpy as np
import pandas as pd

from .main import MultiFitter, ProfileGenerator
from .model import compile_model

KINDS = ("steps", "constant", "ramp", "daily", "sun", "schedule", "random")
MAX_ROWS = 500_000


def _f(d, key, default):
    v = d.get(key, default)
    try:
        return float(default if v is None or v == "" else v)
    except (TypeError, ValueError):
        raise ValueError(f"'{key}' must be a number")


def time_axis(spec):
    """! The DatetimeIndex described by start, interval (seconds) and length (rows)."""
    n = int(_f(spec, "length", 288))
    if not 2 <= n <= MAX_ROWS:
        raise ValueError(f"length must be between 2 and {MAX_ROWS:,} rows")
    step = _f(spec, "interval", 300)
    if step <= 0:
        raise ValueError("interval must be positive")
    start = pd.Timestamp(spec.get("start") or "2025-01-01 00:00")
    if start.tzinfo is not None:
        start = start.tz_convert("UTC").tz_localize(None)
    return pd.DatetimeIndex(start + pd.to_timedelta(np.arange(n) * step, unit="s"), name="time")


def column(col, idx, rng):
    """! One generated column as a numpy array."""
    kind = col.get("kind", "constant")
    n = len(idx)
    hours = (idx.hour + idx.minute / 60 + idx.second / 3600).to_numpy()
    if kind == "steps":
        steps = col.get("steps") or []
        if not steps:
            raise ValueError(f"{col.get('name')}: add at least one step")
        flat = []
        for value, until in steps:
            flat += [float(value), int(until)]
        name = col.get("name") or "x"
        vals = ProfileGenerator(n, {name: flat})[name].to_numpy()[:n]
        vals = pd.Series(vals).ffill().bfill().to_numpy()
    elif kind == "constant":
        vals = np.full(n, _f(col, "value", 0))
    elif kind == "ramp":
        vals = np.linspace(_f(col, "start_value", 0), _f(col, "end_value", 1), n)
    elif kind == "daily":
        vals = _f(col, "mean", 0) + _f(col, "amplitude", 1) * np.cos((hours - _f(col, "peak_hour", 15)) / 24 * 2 * np.pi)
    elif kind == "sun":
        rise, sset, peak = _f(col, "sunrise", 8), _f(col, "sunset", 17), _f(col, "peak", 500)
        if sset <= rise:
            raise ValueError(f"{col.get('name')}: sunset must be after sunrise")
        frac = (hours - rise) / (sset - rise)
        vals = np.where((frac > 0) & (frac < 1), peak * np.sin(np.clip(frac, 0, 1) * np.pi), 0.0)
    elif kind == "schedule":
        a, b = _f(col, "from_hour", 7), _f(col, "to_hour", 22)
        inside = (hours >= a) & (hours < b) if a <= b else (hours >= a) | (hours < b)
        vals = np.where(inside, _f(col, "on", 1), _f(col, "off", 0))
    elif kind == "random":
        mean, step = _f(col, "mean", 0), _f(col, "step", 0.1)
        vals = mean + np.cumsum(rng.normal(0, step, n))
        lo, hi = col.get("min"), col.get("max")
        if lo not in (None, "") or hi not in (None, ""):
            vals = np.clip(vals, None if lo in (None, "") else float(lo), None if hi in (None, "") else float(hi))
    else:
        raise ValueError(f"Unknown kind '{kind}'. Use one of: {', '.join(KINDS)}")
    noise = _f(col, "noise", 0)
    if noise:
        vals = vals + rng.normal(0, noise, n)
    return vals.astype(float)


def simulate(df, sim, interval):
    """! Run a model on generated inputs; returns the model output column(s) as a dict of arrays."""
    text = sim.get("model") or ""
    _, _, info = compile_model(text)
    missing = [i for i in info["inputs"] if i != "dt" and i not in df.columns]
    if missing:
        raise ValueError("The model needs these columns, add them to the profile: " + ", ".join(missing))
    target = sim.get("target") or (info["states"][0] if info["states"] else info["outputs"][-1])
    if target not in info["outputs"]:
        raise ValueError(f"'{target}' is not calculated by the model")
    params = {k: _f(sim.get("params", {}), k, 1.0) for k in info["fit"] + info["fixed"]}
    mf = MultiFitter(model=text)
    mf.dt = float(interval)
    mf.loadData(df.reset_index(drop=True))
    ini = sim.get("initial")
    initial = {}
    for s in info["states"]:
        v = ini.get(s) if isinstance(ini, dict) else ini
        if v not in (None, ""):
            initial[s] = float(v)
    out = mf.run(params=params, initial=initial, outputs=[target])
    if not out["ok"]:
        raise ValueError("The model stopped with a numeric error for these parameters")
    return {target: out[target]}


def generate(spec):
    """! Build the DataFrame for a spec (datetime index, one column per profile, plus the model output)."""
    idx = time_axis(spec)
    rng = np.random.default_rng(int(_f(spec, "seed", 1)))
    cols = spec.get("columns") or []
    names = [c.get("name", "").strip() for c in cols]
    if not cols:
        raise ValueError("Add at least one column")
    if any(not n for n in names) or len(set(names)) != len(names):
        raise ValueError("Every column needs its own name")
    df = pd.DataFrame({c["name"].strip(): column(c, idx, rng) for c in cols}, index=idx)
    sim = spec.get("simulate")
    if sim and sim.get("enabled", True) and sim.get("model"):
        for name, vals in simulate(df, sim, _f(spec, "interval", 300)).items():
            noise = _f(sim, "noise", 0)
            df[name] = vals + (rng.normal(0, noise, len(vals)) if noise else 0)
    return df


def to_csv_bytes(df):
    """! The generated frame as a plain CSV (ISO timestamps, comma separated) for the import pipeline."""
    out = df.copy()
    out.index = out.index.strftime("%Y-%m-%d %H:%M:%S")
    return out.to_csv(float_format="%.6g").encode("utf-8")


def from_profile(profile, length=None, start="2025-01-01 00:00", interval=60):
    """! Convert an old-style ProfileGenerator dict ({name: [value, upto, ...]}) into a spec."""
    cols = []
    last = 0
    for name, flat in profile.items():
        steps = [[flat[i], flat[i + 1]] for i in range(0, len(flat) - 1, 2)]
        last = max(last, max(u for _, u in steps))
        cols.append({"name": name, "kind": "steps", "steps": steps})
    return {"start": start, "interval": interval, "length": int(length or last), "columns": cols}


ROOM_EXAMPLE = {
    "start": "2025-01-06 00:00", "interval": 300, "length": 2016, "seed": 1,
    "columns": [
        {"name": "Tenv", "kind": "daily", "mean": 4, "amplitude": 4, "peak_hour": 15, "noise": 0.15},
        {"name": "Psol", "kind": "sun", "peak": 400, "sunrise": 8, "sunset": 16.5, "noise": 0},
        {"name": "Pe", "kind": "schedule", "on": 0.45, "off": 0, "from_hour": 6.5, "to_hour": 22, "noise": 0},
    ],
    "simulate": {"enabled": True, "target": "Tobj", "initial": 17, "noise": 0.03,
                 "params": {"U": 0.05, "C": 3000, "gsol": 1.0}},
}
