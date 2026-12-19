"""! @brief Web UI backend for fimufit (FastAPI).

Run with ``fimufit-ui`` (opens the browser) or ``python -m mufit.ui``.

Projects live in a workspace folder (default ~/fimufit, override with FIMUFIT_HOME or --data):

    <home>/projects/<id>/project.json   settings: files, column mapping, model, parameters, results
    <home>/projects/<id>/files/<fid>    the uploaded CSV files, untouched
    <home>/projects/<id>/merged.pkl     the merged dataset (rebuilt by "Merge")

Set FIMUFIT_PASSWORD to require a password (HTTP basic auth, any user name) when hosting.
"""
import base64
import io
import json
import os
import re
import secrets
import shutil
import threading
import time
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .. import dataprep as dp
from .. import profiles as pg
from ..main import METHODS, MultiFitter, metrics
from ..model import EXAMPLE_MODEL, ModelError, compile_model

STATIC = Path(__file__).parent / "static"
SAMPLES = Path(__file__).parent.parent / "sample_data"
MAX_UPLOAD = int(os.environ.get("FIMUFIT_MAX_UPLOAD_MB", "200")) * 1024 * 1024

SAMPLE_MODEL = """# Single-zone room model, fitted to the example data
# $ = fit this parameter, * = fixed constant, other names = data columns
# dt is the time step in seconds
Qtr   = (Tenv - Tobj) * 0.001 / $U      # heat loss to outside (kW)
Qsol  = Psol * 0.001 * $gsol            # solar gain through the windows (kW)
Qel   = Pe                              # heater power (already in kW)
dTobj = (Qtr + Qsol + Qel) * dt / $C    # temperature change this step
Tobj  = Tobj + dTobj                    # state: previous value + change
"""


def home():
    h = Path(os.environ.get("FIMUFIT_HOME", Path.home() / "fimufit"))
    (h / "projects").mkdir(parents=True, exist_ok=True)
    return h


def _safe_id(pid):
    if not re.fullmatch(r"[a-z0-9]{6,32}", pid or ""):
        raise HTTPException(404, "Unknown project")
    return pid


def pdir(pid):
    d = home() / "projects" / _safe_id(pid)
    if not d.exists():
        raise HTTPException(404, "Unknown project")
    return d


def load(pid):
    with open(pdir(pid) / "project.json", encoding="utf-8") as f:
        return json.load(f)


def save(p):
    d = home() / "projects" / p["id"]
    d.mkdir(parents=True, exist_ok=True)
    p["updated"] = time.time()
    tmp = d / "project.json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(p, f, indent=1, default=_json_default)
    os.replace(tmp, d / "project.json")
    return p


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    raise TypeError(type(o))


def clean(v):
    """JSON safe floats (no NaN/inf)."""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return None if (v != v or v in (float("inf"), float("-inf"))) else v
    if isinstance(v, np.integer):
        return int(v)
    return v


def new_project(name):
    pid = uuid.uuid4().hex[:12]
    p = {"id": pid, "name": name or "Untitled project", "created": time.time(), "files": [],
         "targets": {}, "order": [], "merge": {"interval": None, "start": None, "end": None, "gap_limit": 12},
         "merged": None,
         "model": {"text": EXAMPLE_MODEL, "target": None, "params": {}, "fixed": {}, "initial": {}},
         "split": 0.7, "fit": None,
         "filters": [], "cases": []}
    return save(p)


def new_case(p, name, filters=None):
    """Create a case dict with its own model copy and filter set."""
    cid = uuid.uuid4().hex[:10]
    return {"id": cid, "name": name or f"Case {len(p.get('cases', [])) + 1}",
            "filters": filters or [],
            "model": {"text": p["model"]["text"], "target": p["model"].get("target"),
                      "params": json.loads(json.dumps(p["model"].get("params", {}))),
                      "fixed": dict(p["model"].get("fixed", {})),
                      "initial": dict(p["model"].get("initial", {}))},
            "fit": None, "uses": []}


BLIND_TRUTH_MODEL = """Qtr = (Tenv - Tobj) * 0.001 / *U
Qsol = Psol * 0.001 * *G * (1 - *blind_loss * Blind)
Qel = Pe
dTobj = (Qtr + Qsol + Qel) * dt / *C
Tobj = Tobj + dTobj"""

BLIND_NIGHT_MODEL = """# Synthetic lab: Blind 0 = open, 1 = closed. Fit glass U at night.
Qtr = (Tenv - Tobj) * 0.001 / $U
Qsol = Psol * 0.001 * *G * (1 - *blind_loss * Blind)
Qel = Pe
dTobj = (Qtr + Qsol + Qel) * dt / *C
Tobj = Tobj + dTobj"""

BLIND_DAY_MODEL = """# Reuse U and C from C1; fit solar G for this blind filter.
Qtr = (Tenv - Tobj) * 0.001 / &C1_U
Qsol = Psol * 0.001 * $G * (1 - *blind_loss * Blind)
Qel = Pe
dTobj = (Qtr + Qsol + Qel) * dt / &C1_C
Tobj = Tobj + dTobj"""


def _blind_example_spec():
    """Synthetic sun/blind experiment with known U and G responses.

    Blind=0 means open and Blind=1 means closed. The open period alternates
    between morning and afternoon, so daytime filters select genuinely
    different responses rather than two copies of the same rows.
    """
    interval, rows_per_day, days = 1800, 48, 10
    steps = []
    for day in range(days):
        row = day * rows_per_day
        morning_open = 0 if day % 2 == 0 else 1
        steps.extend([
            [1, row + 16],                 # night: closed
            [morning_open, row + 24],      # 08:00–12:00
            [1 - morning_open, row + 34],  # 12:00–17:00
            [1, row + 48],                 # evening and night: closed
        ])
    return {
        "start": "2025-01-06 00:00", "interval": interval,
        "length": rows_per_day * days, "seed": 42,
        "columns": [
            {"name": "Tenv", "kind": "daily", "mean": 5, "amplitude": 5,
             "peak_hour": 15, "noise": 0.1},
            {"name": "Psol", "kind": "sun", "peak": 700,
             "sunrise": 7, "sunset": 17, "noise": 0},
            {"name": "Pe", "kind": "schedule", "on": 0.12, "off": 0,
             "from_hour": 7, "to_hour": 22, "noise": 0},
            {"name": "Blind", "kind": "steps", "steps": steps},
        ],
        "simulate": {
            "target": "Tobj", "initial": 18, "noise": 0.02,
            "model": BLIND_TRUTH_MODEL,
            "params": {"U": 0.8, "C": 12000, "G": 0.65, "blind_loss": 0.75},
        },
    }


def add_multi_case_example(p):
    """Create a synthetic sun/blind experiment with three connected cases."""
    spec = _blind_example_spec()
    frame = pg.generate(spec)
    f = add_file(p, "synthetic_sun_blinds.csv", pg.to_csv_bytes(frame))
    f["generator"] = spec
    for col in frame.columns:
        m = f["mapping"].setdefault(col, {"scale": 1.0, "offset": 0.0})
        m.update({"target": col, "scale": 1.0, "offset": 0.0})
    p["targets"], p["order"] = {}, []
    sync_targets(p)
    p["order"] = ["Tobj", "Tenv", "Psol", "Pe", "Blind"]
    p["merge"]["interval"] = spec["interval"]
    p["model"] = {
        "text": BLIND_NIGHT_MODEL, "target": "Tobj",
        "params": {"U": {"value": 0.5, "lo": 0.2, "hi": 1.5, "fit": True}},
        "fixed": {"C": 12000, "G": 0.65, "blind_loss": 0.75}, "initial": {},
    }
    save(p)

    night = new_case(p, "Night · blinds closed", [
        {"column": "Psol", "op": "==", "value": 0},
        {"column": "Blind", "op": "==", "value": 1},
    ])
    night["model"]["params"] = {
        "U": {"value": 0.5, "lo": 0.2, "hi": 1.5, "fit": True},
    }
    night["model"]["fixed"] = {"C": 12000, "G": 0.65, "blind_loss": 0.75}

    def day_case(name, blind):
        case = new_case(p, name, [
            {"column": "Psol", "op": ">", "value": 50},
            {"column": "Blind", "op": "==", "value": blind},
        ])
        case["model"].update({
            "text": BLIND_DAY_MODEL, "target": "Tobj",
            "params": {"G": {"value": 0.4, "lo": 0.05, "hi": 1.2, "fit": True}},
            "fixed": {"blind_loss": 0.75}, "initial": {},
        })
        case["uses"] = [night["id"]]
        return case

    p.setdefault("cases", []).extend([
        night,
        day_case("Day · blinds open", 0),
        day_case("Day · blinds closed", 1),
    ])
    validate_case_graph(p)
    save(p)
    return p


def case_entry(p, cid):
    for c in p.get("cases", []):
        if c["id"] == cid:
            return c
    raise HTTPException(404, "Unknown case")


def project_filtered_df(p, df=None):
    """Apply the project-level filters to the merged dataset."""
    df = merged_df(p["id"]) if df is None else df
    return dp.apply_filters(df, p.get("filters") or [])


def filtered_merged_df(pid, filters):
    """Merged data after project filters and then the supplied case filters."""
    p = load(pid)
    original = merged_df(pid)
    projected, project_info = project_filtered_df(p, original)
    filtered, case_info = dp.apply_filters(projected, filters)
    info = {"kept": len(filtered), "removed": len(original) - len(filtered),
            "per_filter": project_info["per_filter"] + case_info["per_filter"],
            "project": project_info, "case": case_info}
    return filtered, info


def case_fitter(p, case, extra_constants=None, df_override=None, filters_applied=False,
                filter_info=None, original_rows=None):
    """Build a case fitter while preserving its time-grid continuity.

    Case charts show only matching rows, but simulation and fitting use the full
    project-filtered timeline. The case filter is a score/output mask, so a gap
    between selected periods does not create an artificial state jump. Predict's
    ``filters_applied`` path remains strict per-input source selection.
    """
    df = df_override if df_override is not None else merged_df(p["id"])
    filters = case.get("filters", [])
    case_mask = None
    if filters_applied:
        filtered = df
        simulation_df = filtered
        filter_info = dict(filter_info or {"kept": len(df), "removed": 0, "per_filter": []})
        original_rows = len(df) if original_rows is None else original_rows
    else:
        original_rows = len(df) if original_rows is None else original_rows
        projected, project_info = project_filtered_df(p, df)
        filtered, case_info = dp.apply_filters(projected, filters)
        filter_info = {"kept": len(filtered), "removed": original_rows - len(filtered),
                       "per_filter": project_info["per_filter"] + case_info["per_filter"],
                       "project": project_info, "case": case_info}
        if len(filtered) < 3:
            raise HTTPException(400, "Too little data where all model inputs are available.")
        simulation_df = projected
        case_mask = projected.index.isin(filtered.index)
    inherited = {}
    for used_id in case.get("uses", []):
        used = case_entry(p, used_id)
        if used.get("fit") and not used["fit"].get("stale"):
            # Carry values through multiple inheritance levels; local fitted
            # values on the immediate source take precedence over its inherited ones.
            inherited.update(used["fit"].get("inherited") or {})
            inherited.update(used["fit"].get("params") or {})
    if extra_constants:
        inherited.update(extra_constants)
    mf = build_fitter(p, model_override=case["model"], df_override=simulation_df)
    if inherited:
        mf.loadConstants(inherited)
    if filters_applied:
        project_info = filter_info.get("project") or {}
        case_info = filter_info.get("case") or {}
        project_removed = project_info.get("removed", 0)
        case_removed = case_info.get("removed", 0)
        filter_info["project_filter_removed"] = project_removed
        filter_info["case_filter_removed"] = case_removed
        filter_info["prediction_removed"] = (
            max(0, original_rows - project_removed - case_removed - len(df))
            + max(0, len(df) - len(mf.DF))
        )
        mask = np.ones(len(mf.DF), dtype=bool)
    else:
        # build_fitter may trim incomplete leading/trailing input rows. Align
        # the case mask to the exact index it actually simulates.
        mask = pd.Series(case_mask, index=projected.index).reindex(
            mf.time_index, fill_value=False).to_numpy(dtype=bool)
        if int(mask.sum()) < 3:
            raise HTTPException(400, "Too little data where all model inputs are available.")
    filter_info["kept"] = int(mask.sum())
    filter_info["removed"] = max(0, original_rows - int(mask.sum()))
    mf.case_filter_info = filter_info
    mf.case_inherited = inherited
    mf.case_row_mask = mask
    return mf


def merged_df(pid):
    f = pdir(pid) / "merged.pkl"
    if not f.exists():
        raise HTTPException(400, "Merge your data first (step 1).")
    return pd.read_pickle(f)


def file_bytes(pid, fid):
    f = pdir(pid) / "files" / re.sub(r"[^a-z0-9]", "", fid)
    if not f.exists():
        raise HTTPException(404, "Unknown file")
    return f.read_bytes()


def file_entry(p, fid):
    for f in p["files"]:
        if f["id"] == fid:
            return f
    raise HTTPException(404, "Unknown file")


def add_file(p, name, raw):
    info = dp.inspect(raw, name)
    fid = uuid.uuid4().hex[:10]
    (pdir(p["id"]) / "files").mkdir(exist_ok=True)
    (pdir(p["id"]) / "files" / fid).write_bytes(raw)
    hold = info["settings"]["layout"] == "long"  # change-only logs (Home Assistant): hold last value
    mapping = dp.default_mapping(info["columns"])
    entry = {"id": fid, "name": name, "settings": info["settings"], "time": info["time"],
             "columns": info["columns"], "headers": info["headers"], "rows": info["rows"],
             "preview": info["preview"], "mapping": mapping, "hold": hold}
    p["files"].append(entry)
    for m in mapping.values():
        t = m.get("target")
        if t and t not in p["targets"]:
            p["targets"][t] = {"agg": "mean", "fill": "ffill" if hold else "interpolate", "transform": "none"}
            p["order"].append(t)
    return entry


def sync_targets(p):
    """Keep the target list in step with the mappings (drop unused, add new)."""
    used = []
    for f in p["files"]:
        for m in f["mapping"].values():
            if m.get("target") and m["target"] not in used:
                used.append(m["target"])
    for t in used:
        if t not in p["targets"]:
            hold = any(f.get("hold") for f in p["files"] if t in [m.get("target") for m in f["mapping"].values()])
            p["targets"][t] = {"agg": "mean", "fill": "ffill" if hold else "interpolate", "transform": "none"}
    for t in list(p["targets"]):
        if t not in used and not p["targets"][t].get("keep_empty"):
            del p["targets"][t]
    p["order"] = [t for t in p.get("order", []) if t in p["targets"]] + \
                 [t for t in p["targets"] if t not in p.get("order", [])]


def series_payload(df, columns=None, max_points=4000):
    columns = [c for c in (columns or list(df.columns)) if c in df.columns]
    idx = [str(t) for t in df.index] if not isinstance(df.index, pd.DatetimeIndex) else \
        df.index.strftime("%Y-%m-%d %H:%M:%S").tolist()
    x, ys = dp.decimate(idx, [df[c].to_numpy(dtype=float) for c in columns], max_points)
    return {"x": x, "series": {c: y for c, y in zip(columns, ys)}}


# ---------------------------------------------------------------------- model helpers
def model_summary(p, df=None):
    m = p["model"]
    lmap, ldict, info = compile_model(m["text"])
    cols = list(df.columns) if df is not None else (p.get("merged") or {}).get("columns", [])
    missing = [i for i in info["inputs"] if i != "dt" and i not in cols]
    targets = [o for o in info["outputs"] if o in cols]
    no_initial = [s for s in info["states"] if s not in cols]
    params = {}
    for name in info["fit"]:
        old = m["params"].get(name, {})
        params[name] = {"value": old.get("value", 1.0), "lo": old.get("lo"), "hi": old.get("hi"),
                        "fit": old.get("fit", True)}
    fixed = {name: m["fixed"].get(name, 1.0) for name in info["fixed"]}
    target = m.get("target") if m.get("target") in targets else (
        info["states"][0] if info["states"] and info["states"][0] in targets else (targets[0] if targets else None))
    warnings = []
    if missing:
        warnings.append("Not in your data: {}. Rename a column in step 1 or change the model.".format(", ".join(missing)))
    if not targets:
        warnings.append("No equation has the same name as a data column, so there is nothing to compare with. "
                        "Name the equation you want to fit after the measured column (e.g. Tobj).")
    for name, pr in params.items():
        if pr["lo"] is None or pr["hi"] is None:
            warnings.append(f"Give {name} a lower and upper bound before fitting.")
            break
    return {"info": {k: v for k, v in info.items() if k != "edges"}, "edges": info["edges"], "missing": missing,
            "case_refs": info.get("case_refs", []),
            "targets": targets, "target": target, "params": params, "fixed": fixed,
            "no_initial": no_initial, "warnings": warnings, "columns": cols}


_CASE_REF_RE = re.compile(r"^&C(\d+)_([A-Za-z_][A-Za-z0-9_]*)$")
_CASE_REF_SUB = re.compile(r"&C(\d+)_([A-Za-z_][A-Za-z0-9_]*)")


def case_number(p, cid):
    """Return the user-facing 1-based case number, or None for an unknown case."""
    for number, case in enumerate(p.get("cases", []), start=1):
        if case["id"] == cid:
            return number
    return None


def case_dependency_ids(p, cid):
    """Return case IDs that must be fitted before ``cid``."""
    case = case_entry(p, cid)
    deps = set(case.get("uses") or [])
    try:
        _, _, info = compile_model(case["model"]["text"])
    except ModelError:
        info = {}
    cases = p.get("cases", [])
    for ref in info.get("case_refs", []):
        match = _CASE_REF_RE.fullmatch(ref)
        if match:
            number = int(match.group(1))
            if 1 <= number <= len(cases):
                deps.add(cases[number - 1]["id"])
    deps.discard(cid)
    return deps


def validate_case_graph(p):
    """Reject circular case dependencies instead of silently guessing an order."""
    graph = {c["id"]: case_dependency_ids(p, c["id"]) for c in p.get("cases", [])}
    visiting, visited = set(), set()

    def visit(node):
        if node in visiting:
            return True
        if node in visited:
            return False
        visiting.add(node)
        for dep in graph.get(node, ()):
            if dep in graph and visit(dep):
                return True
        visiting.remove(node)
        visited.add(node)
        return False

    if any(visit(node) for node in graph):
        raise HTTPException(400, "Case dependencies contain a cycle. Remove the circular reference first.")


def validate_case_fit_dependencies(p, cid):
    """Require every dependency to have a fresh fit before fitting this case."""
    validate_case_graph(p)
    for dep in sorted(case_dependency_ids(p, cid)):
        source = case_entry(p, dep)
        fit = source.get("fit") or {}
        if not fit or fit.get("stale"):
            raise HTTPException(400, f"Fit dependency '{source['name']}' first, or run the cases in dependency order.")


def mark_dependents_stale(p, fitted_cid):
    """Mark direct and transitive dependents of a refit case as stale."""
    stale, frontier = set(), {fitted_cid}
    while frontier:
        next_frontier = set()
        for case in p.get("cases", []):
            if case["id"] in stale or case["id"] in frontier:
                continue
            if case_dependency_ids(p, case["id"]) & frontier:
                stale.add(case["id"])
                next_frontier.add(case["id"])
        frontier = next_frontier
    for case in p.get("cases", []):
        if case["id"] in stale and case.get("fit"):
            case["fit"]["stale"] = True
            case["fit"]["stale_reason"] = f"Dependency '{case_entry(p, fitted_cid)['name']}' was refit"
    return stale


def invalidate_case_fit(p, cid):
    """Invalidate a case result and its dependents after a definition change."""
    case = case_entry(p, cid)
    if case.get("fit"):
        case["fit"]["stale"] = True
        case["fit"]["stale_reason"] = "Case definition changed"
    mark_dependents_stale(p, cid)


def _case_param_value(case, param):
    """Get a parameter from a case fit, or its current starting/fixed value."""
    fit = case.get("fit") or {}
    fitted = {} if fit.get("stale") else (fit.get("params") or {})
    if param in fitted:
        return fitted[param], True
    inherited = {} if fit.get("stale") else (fit.get("inherited") or {})
    if param in inherited:
        return inherited[param], True
    model = case.get("model") or {}
    pr = (model.get("params") or {}).get(param)
    if pr is not None:
        return pr.get("value", 1.0), False
    if param in (model.get("fixed") or {}):
        return model["fixed"][param], False
    return None, False


def resolve_case_refs(p, refs):
    """Resolve &C2_name references to values and dependency metadata.

    Case numbers are 1-based positions in the project's case list.  A fitted
    value wins; before fitting, the source case's starting/fixed value is used
    so the model can still be tested interactively.
    """
    values, deps = {}, []
    cases = p.get("cases", [])
    for ref in refs or []:
        match = _CASE_REF_RE.fullmatch(ref)
        if not match:
            raise HTTPException(400, f"Invalid case reference '{ref}'. Use &C2_name.")
        number, param = int(match.group(1)), match.group(2)
        if number < 1 or number > len(cases):
            raise HTTPException(400, f"Case reference '{ref}' points to a case that does not exist.")
        source = cases[number - 1]
        value, fitted = _case_param_value(source, param)
        if value is None:
            raise HTTPException(400, f"Case '{source['name']}' has no parameter or constant '{param}'.")
        values[ref] = float(value)
        deps.append({"ref": ref, "case": source["id"], "case_number": number,
                     "parameter": param, "fitted": bool(fitted)})
    return values, deps


def prediction_frame(p, body, base_df=None):
    """Build a simulation frame with strict per-input source periods.

    A dataset period is a coverage mask, not a request to extend the last value
    with ``ffill``/``bfill``.  The returned frame keeps its full time axis and
    carries ``common_mask`` for the intersection of the requested output period
    and every selected input's coverage; ``build_fitter`` applies that mask before
    simulation.  Thus a trained input cannot silently turn a test-period
    prediction into a training prediction; disjoint periods are reported instead.

    ``base_df`` may already be case-filtered.  This makes the train/test split
    for a case use that case's rows rather than the project's unfiltered rows.
    """
    if base_df is None:
        base_df, _ = project_filtered_df(p)
    df = base_df.copy()
    sources = body.get("input_sources") or {}
    if not sources:
        return df
    if any(not isinstance(source, dict) for source in sources.values()):
        raise HTTPException(400, "Each input source must be an object.")
    if len(df) < 4:
        raise HTTPException(400, "Not enough rows to select prediction periods.")
    requested_part = body.get("part", "all")
    if requested_part not in ("all", "train", "test"):
        raise HTTPException(400, f"Unknown prediction period '{requested_part}'.")
    split = max(2, min(len(df) - 2, int(round(len(df) * float(p.get("split") or 0.7)))))
    output_mask = np.ones(len(df), dtype=bool)
    if requested_part == "train":
        output_mask[split:] = False
    elif requested_part == "test":
        output_mask[:split - 1] = False

    # Whole-dataset sources need the existing simulation path.  Restrict the
    # frame only when at least one source is actually period-limited/generated.
    limited = any(source.get("source", "dataset") != "dataset" or source.get("part", "all") != "all"
                  for source in sources.values())
    if not limited:
        return df

    coverage = output_mask.copy()
    labels = {"output": requested_part}
    for col, source in sources.items():
        if col not in df.columns:
            raise HTTPException(400, f"Unknown model input '{col}'.")
        kind = source.get("source", "dataset")
        if kind == "dataset":
            part = source.get("part", "all")
            if part not in ("all", "train", "test"):
                raise HTTPException(400, f"Unknown dataset period '{part}'.")
            selected = np.ones(len(df), dtype=bool)
            if part == "train":
                selected[split:] = False
            elif part == "test":
                selected[:split - 1] = False
            if part != "all":
                # Mask first; never fill values from outside this source period.
                df[col] = df[col].where(selected)
            coverage &= selected
            labels[col] = part
        elif kind == "generate":
            spec = source.get("spec") or {}
            spec = {"start": str(df.index[0]), "interval": df.attrs.get("interval") or 60,
                    "length": len(df), "columns": [], **spec}
            try:
                generated = pg.generate(spec)
            except Exception as exc:
                raise HTTPException(400, f"Could not generate '{col}': {exc}")
            if generated.empty or not len(generated.columns):
                raise HTTPException(400, f"The generated profile for '{col}' is empty.")
            series = generated[col] if col in generated.columns else generated.iloc[:, 0]
            aligned = generated.index.union(df.index)
            # Do not ffill here: alignment is only to place the profile on the
            # dataset time axis.  build_fitter may fill gaps inside the final
            # common range, never outside the profile's actual time range.
            series = series.reindex(aligned).sort_index().reindex(df.index)
            in_range = np.asarray((df.index >= generated.index.min()) &
                                  (df.index <= generated.index.max()), dtype=bool)
            series = series.where(in_range)
            if not in_range.any() or not series.notna().any():
                raise HTTPException(400, f"The generated profile for '{col}' does not overlap the dataset.")
            df[col] = series.to_numpy()
            coverage &= in_range
            labels[col] = "generated"
        else:
            raise HTTPException(400, f"Unknown input source '{kind}'.")

    common = coverage & output_mask
    if not common.any():
        detail = ", ".join(f"{k}={v}" for k, v in labels.items())
        raise HTTPException(400, f"No overlapping rows for {detail}. Choose compatible trained/test/whole periods "
                                 "or a generated profile covering the requested period.")
    if common.sum() < 3:
        raise HTTPException(400, "The selected input periods leave fewer than three overlapping rows.")
    # Keep the full time axis for callers of prediction_frame (and for the
    # existing masked-value contract).  build_fitter applies common_mask before
    # simulation, so no row outside the intersection is ever evaluated.
    df.attrs["strict_inputs"] = True
    df.attrs["prediction_restricted"] = True
    df.attrs["requested_part"] = requested_part
    df.attrs["input_periods"] = labels
    df.attrs["common_mask"] = common
    return df


def build_fitter(p, params=None, model_override=None, df_override=None):
    """MultiFitter with the project's model, parameters and merged data (cleaned for simulation).

    model_override  use this model dict instead of p["model"] (for cases)
    df_override     use this DataFrame instead of the merged data (for filtered cases)
    """
    if df_override is None:
        df, _ = project_filtered_df(p)
    else:
        df = df_override
    attrs = dict(df.attrs)
    common_mask = attrs.pop("common_mask", None)
    if common_mask is not None:
        df = df.loc[np.asarray(common_mask, dtype=bool)].copy()
        df.attrs.update(attrs)
    m = model_override if model_override is not None else p["model"]
    s = model_summary({**p, "model": m}, df)
    if s["missing"]:
        raise HTTPException(400, s["warnings"][0])
    if not s["target"]:
        raise HTTPException(400, "Pick which measured column the model should match.")
    mf = MultiFitter(model=m["text"])
    need = [i for i in s["info"]["inputs"] if i != "dt"]
    data = dp.trim_to_complete(df, need) if need else df
    data = data.copy()
    if need:
        # common_mask has already removed every row outside the common source
        # period.  Filling here is therefore safe: it can only fill gaps
        # inside that range and can never extend a trained/test/generated input
        # into another period.
        data[need] = data[need].ffill().bfill()
    if len(data) < 3:
        raise HTTPException(400, "Too little data where all model inputs are available.")
    mf.dt = float(df.attrs.get("interval") or (p.get("merged") or {}).get("interval") or 60)
    mf.loadData(data.reset_index(drop=True))
    mf.time_index = data.index
    mf.strict_inputs = bool(df.attrs.get("strict_inputs"))
    mf.requested_part = df.attrs.get("requested_part")
    mf.input_periods = df.attrs.get("input_periods", {})
    consts = {k: v["value"] for k, v in s["params"].items()}
    consts.update(s["fixed"])
    resolved_refs, case_refs = resolve_case_refs(p, s.get("case_refs", []))
    consts.update(resolved_refs)
    if params:
        consts.update(params)
    mf.loadConstants(consts)
    mf.case_refs = case_refs
    init = {k: v for k, v in (m.get("initial") or {}).items() if v is not None}
    if init:
        mf.loadPredictors(init)
    mf.target = s["target"]
    mf.summary = s
    split = float(p.get("split") or 0.7)
    mf.split_row = max(2, min(len(data) - 2, int(round(len(data) * split))))
    return mf


def sim_payload(mf, mode="free", horizon=1, part="all", params=None, extra=None, row_mask=None, filter_rows=False,
                include_split=True):
    n = len(mf.DF)
    start, stop = {"train": (0, mf.split_row), "test": (mf.split_row - 1, n)}.get(part, (0, n))
    reset = None if mode == "free" else max(1, int(horizon))
    outs = list(mf.lambdaDict)
    mask = None if row_mask is None else np.asarray(row_mask, dtype=bool)[start:stop]
    r = mf.run(params=params, start=start, stop=stop, err=mf.target, reset_every=reset, outputs=outs,
               row_mask=mask)
    tidx = mf.time_index[start:stop]
    frame = pd.DataFrame({k: r[k] for k in outs}, index=tidx)
    frame["__measured"] = r["measured"]
    frame["__residual"] = r["residual"]
    cols = [mf.target, "__measured", "__residual"] + [o for o in outs if o != mf.target] + (extra or [])
    for e in extra or []:
        frame[e] = mf.DF[e].to_numpy()[start:stop]
    measured = r["measured"].copy()
    predicted = r[mf.target].copy()
    if mask is not None:
        measured[~mask] = np.nan
        predicted[~mask] = np.nan
    if filter_rows and mask is not None:
        frame = frame.iloc[np.flatnonzero(mask)]
    payload = series_payload(frame, cols)
    m_all = metrics(measured[1:], predicted[1:])
    out = {"chart": payload, "metrics": m_all, "ok": r["ok"], "target": mf.target, "start": start, "stop": stop,
           "split_time": str(mf.time_index[mf.split_row - 1]) if include_split else None, "outputs": outs,
           "strict_inputs": bool(getattr(mf, "strict_inputs", False)),
           "requested_part": getattr(mf, "requested_part", None),
           "input_periods": getattr(mf, "input_periods", {})}
    if part == "all" and include_split:
        out["metrics_train"] = metrics(measured[1:mf.split_row], predicted[1:mf.split_row])
        out["metrics_test"] = metrics(measured[mf.split_row:], predicted[mf.split_row:])
    return out


def _index_labels(index):
    if isinstance(index, pd.DatetimeIndex):
        return index.strftime("%Y-%m-%d %H:%M:%S").tolist()
    return [str(t) for t in index]


def _prediction_scope(p, case, scope):
    """Return the dataframe and metadata for an explicit prediction scope."""
    original = merged_df(p["id"])
    if scope not in ("case", "project", "original"):
        raise HTTPException(400, "Unknown data scope. Use case, project, or original.")
    if case is None and scope == "case":
        scope = "project"
    if scope == "case":
        base, info = filtered_merged_df(p["id"], case.get("filters", []))
    elif scope == "project":
        base, project_info = project_filtered_df(p, original)
        _, case_info = dp.apply_filters(base, (case or {}).get("filters", []))
        info = {"kept": len(base), "removed": len(original) - len(base),
                "project": project_info, "case": case_info}
    else:
        base = original.copy()
        projected, project_info = project_filtered_df(p, original)
        _, case_info = dp.apply_filters(projected, (case or {}).get("filters", []))
        info = {"kept": len(base), "removed": 0, "project": project_info, "case": case_info}
    info["scope"] = scope
    return base, info, original


def case_prediction(p, case, body, scope="case"):
    """Run one case on an explicit scope and retain its filter mask for merging."""
    base, _, original = _prediction_scope(p, case, scope)
    _, _, info = compile_model(case["model"]["text"])
    allowed = set(info["inputs"])
    body = dict(body)
    body["input_sources"] = {k: v for k, v in (body.get("input_sources") or {}).items()
                             if k in allowed}
    simulation_base = base
    if scope == "case":
        # Keep the full project-filtered timeline for state continuity. The
        # case filter becomes a mask for scoring and the visible output rows.
        simulation_base, _ = project_filtered_df(p, original)
    df = prediction_frame(p, body, base_df=simulation_base)
    if scope == "case":
        mf = case_fitter(p, case, df_override=df, filters_applied=False,
                         original_rows=len(original))
        filter_rows = True
        case_mask = mf.case_row_mask
    else:
        mf = case_fitter(p, case, df_override=df, filters_applied=True,
                         filter_info={"kept": len(df), "removed": 0, "per_filter": []},
                         original_rows=len(df))
        filter_rows = False
        case_filtered, _ = dp.apply_filters(base, case.get("filters", []))
        case_mask = pd.Series(base.index.isin(case_filtered.index), index=base.index).reindex(
            mf.time_index, fill_value=False).to_numpy(dtype=bool)
    strict = bool(df.attrs.get("strict_inputs"))
    out = sim_payload(mf, body.get("mode", "free"), body.get("horizon", 1),
                      "all" if strict else body.get("part", "all"),
                      extra=[c for c in body.get("extra", []) if c in mf.DF.columns],
                      row_mask=mf.case_row_mask, filter_rows=filter_rows,
                      include_split=not strict)
    start, stop = out["start"], out["stop"]
    mask_out = case_mask[start:stop]
    if filter_rows:
        mask_out = mask_out[np.asarray(mf.case_row_mask[start:stop], dtype=bool)]
    out["params"] = {k: mf.constants[k] for k in mf.summary["params"]}
    out["parameters"] = {k: mf.constants[k] for k in mf.constants}
    out["filter_info"] = mf.case_filter_info
    out["filter_info"]["scope"] = scope
    out["inherited"] = mf.case_inherited
    out["case_refs"] = getattr(mf, "case_refs", [])
    out["case"] = {"id": case["id"], "name": case["name"], "number": case_number(p, case["id"])}
    out["data_scope"] = scope
    out["case_mask"] = mask_out.tolist()
    return mf, out


def multi_case_prediction(p, body):
    """Run every case and merge matching rows into one prediction result."""
    cases = p.get("cases") or []
    if len(cases) < 2:
        raise HTTPException(400, "Combined prediction needs at least two cases.")
    scope = body.get("data_scope", "case")
    if scope not in ("case", "project", "original"):
        raise HTTPException(400, "Unknown data scope. Use case, project, or original.")
    results = []
    for case in cases:
        mf, out = case_prediction(p, case, body, scope)
        results.append((case, mf, out))
    targets = {out["target"] for _, _, out in results}
    if len(targets) != 1:
        raise HTTPException(400, "Combined prediction requires the same target in every case.")
    target = targets.pop()

    # Show the whole selected scope, including rows not covered by any case.
    original = merged_df(p["id"])
    if scope == "project":
        coverage_df, _ = project_filtered_df(p, original)
    else:
        coverage_df = original
    x = _index_labels(coverage_df.index)
    for _, _, out in results:
        x.extend(v for v in out["chart"]["x"] if v not in x)
    x = sorted(set(x))
    positions = {v: i for i, v in enumerate(x)}
    combined, coverage_count = [None] * len(x), [0] * len(x)
    case_series, simulations = {}, []
    for number, (case, mf, out) in enumerate(results, start=1):
        label = f"C{number} · {case['name']}"
        values = out["chart"]["series"].get(target) or []
        mask = out.get("case_mask") or [True] * len(out["chart"]["x"])
        series = [None] * len(x)
        for j, (xv, value) in enumerate(zip(out["chart"]["x"], values)):
            if j >= len(mask) or not mask[j] or value is None:
                continue
            k = positions[xv]
            series[k] = value
            coverage_count[k] += 1
            if combined[k] is None:
                combined[k] = value
        case_series[f"{label} · {target}"] = series
        simulations.append({
            "id": case["id"], "name": case["name"], "number": number,
            "chart": out["chart"], "metrics": out["metrics"], "outputs": out["outputs"],
            "parameters": out.get("parameters", {}), "case_mask": mask,
            "data_scope": scope,
        })

    measured_by_time = {}
    if target in coverage_df.columns:
        measured_by_time = dict(zip(_index_labels(coverage_df.index), coverage_df[target].tolist()))
    measured = [measured_by_time.get(v) for v in x]
    residual = [m - v if m is not None and v is not None else None
                for m, v in zip(measured, combined)]
    chart_series = {"__measured": measured, "__residual": residual, target: combined,
                    **case_series}
    covered = sum(v > 0 for v in coverage_count)
    return clean({
        "chart": {"x": x, "series": chart_series},
        "metrics": metrics(np.asarray(measured, dtype=float), np.asarray(combined, dtype=float)),
        "target": target, "outputs": [target, *case_series.keys()],
        "simulations": simulations,
        "coverage": {"rows": len(x), "covered": int(covered),
                     "uncovered": int(len(x) - covered),
                     "overlap": int(sum(v > 1 for v in coverage_count))},
        "strict_inputs": any(out["strict_inputs"] for _, _, out in results),
        "data_scope": scope, "case": {"id": "all", "name": "All cases", "number": None},
        "ok": all(out["ok"] for _, _, out in results), "split_time": None,
        "requested_part": body.get("part", "all"),
    })


# ---------------------------------------------------------------------- jobs
JOBS = {}
JOBS_LOCK = threading.Lock()
PROJECT_WRITE_LOCK = threading.Lock()


def start_fit(p, body):
    mf = build_fitter(p)
    s = mf.summary
    to_fit = [k for k, v in s["params"].items() if v.get("fit", True) and p["model"]["params"].get(k, {}).get("fit", True)]
    if not to_fit:
        raise HTTPException(400, "Tick at least one parameter to fit.")
    mf.setSolveList(Array=to_fit)
    method = body.get("method", "differential_evolution")
    if method not in METHODS:
        raise HTTPException(400, "Unknown method")
    bounds = {}
    for k in to_fit:
        pr = p["model"]["params"].get(k, {})
        if pr.get("lo") is not None and pr.get("hi") is not None:
            bounds[k] = [float(pr["lo"]), float(pr["hi"])]
    if len(bounds) != len(to_fit):
        if method in ("differential_evolution", "grid") or bounds:
            raise HTTPException(400, "Set a lower and upper bound for every parameter you fit.")
        bounds = None
    jid = uuid.uuid4().hex[:12]
    job = {"id": jid, "project": p["id"], "status": "running", "evals": 0, "best": None, "params": {},
           "history": [], "started": time.time(), "cancel": False, "result": None, "error": None,
           "method": method, "maxiter": int(body.get("maxiter") or 100)}

    def progress(n, best, params):
        job["evals"], job["best"], job["params"] = n, best, params
        if n % 5 == 0 or n < 50:
            job["history"].append([n, best])
        return job["cancel"]

    def work():
        try:
            res = mf.fit(mf.target, method=method, bounds=bounds, metric=body.get("metric", "rmse"),
                         start=0, stop=mf.split_row, maxiter=job["maxiter"], progress=progress,
                         reset_every=None if body.get("mode", "free") == "free" else int(body.get("horizon") or 1))
            with PROJECT_WRITE_LOCK:
                q = load(p["id"])
                for k, v in res["params"].items():
                    q["model"]["params"].setdefault(k, {})["value"] = v
                res.pop("history", None)
                q["fit"] = clean({**res, "finished": time.time(), "fitted": to_fit, "bounds": bounds,
                                  "mode": body.get("mode", "free"), "horizon": int(body.get("horizon") or 1)})
                save(q)
                job["result"] = q["fit"]
            job["status"] = "cancelled" if res["cancelled"] else "done"
        except Exception as exc:  # report any failure to the UI instead of a silent dead thread
            job["status"], job["error"] = "error", str(exc)

    with JOBS_LOCK:
        JOBS[jid] = job
    threading.Thread(target=work, daemon=True).start()
    return job


# ---------------------------------------------------------------------- app
def create_app():
    app = FastAPI(title="fimufit", docs_url="/api/docs", redoc_url=None)
    password = os.environ.get("FIMUFIT_PASSWORD")

    @app.middleware("http")
    async def auth(request: Request, call_next):
        if password:
            hdr = request.headers.get("authorization", "")
            ok = False
            if hdr.startswith("Basic "):
                try:
                    _, pw = base64.b64decode(hdr[6:]).decode().split(":", 1)
                    ok = secrets.compare_digest(pw, password)
                except Exception:
                    ok = False
            if not ok:
                return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="fimufit"'})
        return await call_next(request)

    @app.exception_handler(ModelError)
    async def model_error(_, exc):
        return JSONResponse({"detail": str(exc), "line": exc.line}, status_code=400)

    @app.get("/api/info")
    def info():
        from .. import __version__
        return {"version": __version__, "methods": METHODS, "home": str(home()),
                "aggs": dp.AGGS, "fills": dp.FILLS, "transforms": dp.TRANSFORMS,
                "filter_ops": dp.FILTER_OPS, "outlier_methods": dp.OUTLIER_METHODS}

    # ---- projects
    @app.get("/api/projects")
    def projects():
        out = []
        for d in sorted((home() / "projects").iterdir(), key=lambda d: -d.stat().st_mtime):
            try:
                p = json.loads((d / "project.json").read_text(encoding="utf-8"))
                out.append({"id": p["id"], "name": p["name"], "updated": p.get("updated"), "files": len(p["files"]),
                            "fitted": bool(p.get("fit"))})
            except (OSError, ValueError, KeyError):
                continue
        return out

    @app.post("/api/projects")
    async def create(request: Request):
        body = await request.json()
        if body.get("multi_case") and not body.get("example"):
            raise HTTPException(400, "The multi-case example requires example data.")
        p = new_project(body.get("name"))
        if body.get("example"):
            if body.get("multi_case"):
                add_multi_case_example(p)
                do_merge(p)
                save(p)
            else:
                for f in sorted(SAMPLES.glob("*")):
                    add_file(p, f.name, f.read_bytes())
                apply_example_mapping(p)
                p["model"]["text"] = SAMPLE_MODEL
                p["model"]["target"] = "Tobj"
                p["model"]["params"] = {"U": {"value": 0.1, "lo": 0.005, "hi": 1.0, "fit": True},
                                        "C": {"value": 1000, "lo": 100, "hi": 20000, "fit": True},
                                        "gsol": {"value": 1.0, "lo": 0.0, "hi": 3.0, "fit": True}}
                sync_targets(p)
                save(p)
                do_merge(p)
        return load(p["id"])

    @app.get("/api/projects/{pid}")
    def get_project(pid: str):
        return load(pid)

    @app.patch("/api/projects/{pid}")
    async def patch_project(pid: str, request: Request):
        body = await request.json()
        p = load(pid)
        for key in ("name", "targets", "order", "merge", "split", "filters"):
            if key in body:
                p[key] = body[key]
        if "model" in body:
            p["model"].update(body["model"])
        if "renames" in body:  # {old_target: new_target}
            for old, new in body["renames"].items():
                new = re.sub(r"\W+", "_", new).strip("_")
                if not new or new[0].isdigit():
                    raise HTTPException(400, "Column names must start with a letter and use only letters, digits and _")
                for f in p["files"]:
                    for m in f["mapping"].values():
                        if m.get("target") == old:
                            m["target"] = new
                if old in p["targets"]:
                    p["targets"][new] = p["targets"].pop(old)
                p["order"] = [new if t == old else t for t in p["order"]]
        sync_targets(p)
        return save(p)

    @app.delete("/api/projects/{pid}")
    def delete_project(pid: str):
        shutil.rmtree(pdir(pid))
        return {"ok": True}

    # ---- files
    @app.post("/api/projects/{pid}/files")
    async def upload(pid: str, files: list[UploadFile] = File(...)):
        p = load(pid)
        added = []
        for up in files:
            raw = await up.read()
            if len(raw) > MAX_UPLOAD:
                raise HTTPException(413, f"{up.filename} is larger than {MAX_UPLOAD // 2**20} MB")
            try:
                added.append(add_file(p, up.filename or "upload.csv", raw)["id"])
            except Exception as exc:
                raise HTTPException(400, f"Could not read {up.filename}: {exc}")
        sync_targets(p)
        save(p)
        return {"project": p, "added": added}

    @app.patch("/api/projects/{pid}/files/{fid}")
    async def update_file(pid: str, fid: str, request: Request):
        body = await request.json()
        p = load(pid)
        f = file_entry(p, fid)
        if "settings" in body:  # re-read with new parse settings
            f["settings"].update(body["settings"])
            raw = file_bytes(pid, fid)
            df = dp.read(raw, f["settings"])
            f["headers"] = list(df.columns)
            f["rows"] = len(df)
            f["preview"] = df.head(8).fillna("").astype(str).values.tolist()
            tcfg = dp.detect_time(df) if body.get("redetect_time", True) else f["time"]
            f["time"] = tcfg
            cols = []
            for c in df.columns:
                if c in (tcfg.get("column"), tcfg.get("column2")):
                    continue
                ratio = dp.numeric_ratio(df[c].head(500), f["settings"]["decimal"])
                cols.append({"name": c, "numeric": ratio > 0.5, "ratio": ratio,
                             "sample": df[c].dropna().astype(str).head(3).tolist(), "constant": False})
            f["columns"] = cols
            old = f["mapping"]
            f["mapping"] = {c["name"]: old.get(c["name"], dp.default_mapping([c])[c["name"]]) for c in cols}
        if "time" in body:
            f["time"].update(body["time"])
        if "mapping" in body:
            for col, m in body["mapping"].items():
                if col in f["mapping"]:
                    for key in ("scale", "offset", "shift"):
                        if key in m:
                            try:
                                m[key] = float(m[key])
                            except (TypeError, ValueError):
                                raise HTTPException(400, f"{key} must be a number")
                            if not np.isfinite(m[key]):
                                raise HTTPException(400, f"{key} must be a finite number")
                    if m.get("target"):
                        m["target"] = re.sub(r"\W+", "_", m["target"]).strip("_") or None
                    f["mapping"][col].update(m)
        if "name" in body:
            f["name"] = body["name"]
        sync_targets(p)
        save(p)
        return p

    @app.delete("/api/projects/{pid}/files/{fid}")
    def delete_file(pid: str, fid: str):
        p = load(pid)
        file_entry(p, fid)
        p["files"] = [f for f in p["files"] if f["id"] != fid]
        (pdir(pid) / "files" / fid).unlink(missing_ok=True)
        sync_targets(p)
        return save(p)

    @app.get("/api/projects/{pid}/files/{fid}/chart")
    def file_chart(pid: str, fid: str):
        p = load(pid)
        f = file_entry(p, fid)
        try:
            df = dp.to_series(file_bytes(pid, fid), f)
        except Exception as exc:
            raise HTTPException(400, f"Could not read this file with the current settings: {exc}")
        ok_time = int(df.index.notna().sum())
        return clean({"chart": series_payload(df), "rows": len(df), "parsed_times": ok_time,
                      "first": str(df.index.min()) if len(df) else None,
                      "last": str(df.index.max()) if len(df) else None})

    @app.get("/api/projects/{pid}/sources")
    def sources(pid: str, points: int = 1500):
        """Every mapped column on its own (after units and time shift), for the alignment editor."""
        p = load(pid)
        lanes, per_target = [], {}
        for f in p["files"]:
            try:
                series = dp.source_series(file_bytes(pid, f["id"]), f)
            except Exception as exc:
                raise HTTPException(400, f"{f['name']}: {exc}")
            for orig, ser in series.items():
                m = f["mapping"][orig]
                valid = ser.dropna()
                if valid.empty:
                    continue
                x, ys = dp.decimate(valid.index.strftime("%Y-%m-%d %H:%M:%S").tolist(), [valid.to_numpy()],
                                    max(200, min(points, 6000)))
                step = valid.index.to_series().diff().dt.total_seconds().median() if len(valid) > 2 else None
                lanes.append({"fid": f["id"], "file": f["name"], "col": orig, "target": m["target"],
                              "scale": m.get("scale", 1.0), "offset": m.get("offset", 0.0),
                              "shift": m.get("shift", 0.0), "file_shift_hours": f["time"].get("shift_hours", 0),
                              "x": x, "y": ys[0], "n": int(len(valid)), "step": step,
                              "start": str(valid.index.min()) if len(valid) else None,
                              "end": str(valid.index.max()) if len(valid) else None})
                per_target.setdefault(m["target"], []).append(ser)
        order = {t: i for i, t in enumerate(p.get("order", []))}
        lanes.sort(key=lambda l: (order.get(l["target"], 999), l["file"], l["col"]))
        combined = [pd.concat(v).sort_index() for v in per_target.values()]
        ov = dp.overlap(combined) if combined else None
        return clean({"lanes": lanes, "overlap": [str(ov[0]), str(ov[1])] if ov else None,
                      "interval": (p.get("merged") or {}).get("interval")})

    # ---- generated data
    def _spec_with_model(p, spec):
        spec = json.loads(json.dumps(spec))
        sim = spec.get("simulate") or {}
        if sim.get("enabled") and not sim.get("model"):
            sim["model"] = p["model"]["text"]
        spec["simulate"] = sim if sim.get("enabled") else None
        return spec

    @app.get("/api/profiles/templates")
    def profile_templates():
        from ..main import Profile
        return {"kinds": pg.KINDS,
                "templates": {"room": {"label": "Heated room: outdoor temperature, sun, heater", "spec": pg.ROOM_EXAMPLE},
                              "mufit": {"label": "Original mufit test profile (ProfileGenerator)",
                                        "spec": {**pg.from_profile(Profile), "interval": 60,
                                                 "simulate": {"enabled": False}}},
                              "empty": {"label": "Empty", "spec": {"start": "2025-01-01 00:00", "interval": 300,
                                                                   "length": 288, "columns": [],
                                                                   "simulate": {"enabled": False}}}}}

    @app.post("/api/projects/{pid}/generate/preview")
    async def generate_preview(pid: str, request: Request):
        body = await request.json()
        p = load(pid)
        try:
            df = pg.generate(_spec_with_model(p, body.get("spec") or {}))
        except Exception as exc:  # shown next to the form
            raise HTTPException(400, str(exc))
        return clean({"chart": series_payload(df, max_points=2000), "rows": len(df),
                      "start": str(df.index[0]), "end": str(df.index[-1])})

    @app.post("/api/projects/{pid}/generate")
    async def generate_file(pid: str, request: Request):
        body = await request.json()
        p = load(pid)
        spec = body.get("spec") or {}
        try:
            raw = pg.to_csv_bytes(pg.generate(_spec_with_model(p, spec)))
        except Exception as exc:
            raise HTTPException(400, str(exc))
        name = (body.get("name") or "generated").strip()
        name = re.sub(r"[^\w .-]+", "_", name) + ("" if name.lower().endswith(".csv") else ".csv")
        fid = body.get("fid")
        if fid:
            f = file_entry(p, fid)
            (pdir(pid) / "files" / f["id"]).write_bytes(raw)
            info = dp.inspect(raw, name)
            fresh = dp.default_mapping(info["columns"])
            f.update({"name": name, "settings": info["settings"], "time": {**info["time"], "shift_hours": f["time"].get("shift_hours", 0)},
                      "columns": info["columns"], "headers": info["headers"], "rows": info["rows"], "preview": info["preview"],
                      "mapping": {c: f["mapping"].get(c, fresh[c]) for c in fresh}})
        else:
            f = add_file(p, name, raw)
        f["generator"] = spec
        sync_targets(p)
        save(p)
        try:
            do_merge(p)
        except HTTPException:
            pass
        return {"project": load(pid), "fid": f["id"]}

    # ---- merge
    def do_merge(p):
        frames = []
        for f in p["files"]:
            try:
                frames.append(dp.to_series(file_bytes(p["id"], f["id"]), f))
            except Exception as exc:
                raise HTTPException(400, f"{f['name']}: {exc}")
        cfg = dict(p["merge"])
        cfg["targets"] = p["targets"]
        cfg["order"] = p["order"]
        df = dp.merge(frames, cfg)
        if df.empty:
            raise HTTPException(400, "Nothing to merge: map at least one column to a name.")
        df.to_pickle(pdir(p["id"]) / "merged.pkl")
        p["merged"] = {"rows": len(df), "interval": df.attrs["interval"], "columns": list(df.columns),
                       "start": str(df.index.min()), "end": str(df.index.max()), "time": time.time()}
        save(p)
        return df

    @app.post("/api/projects/{pid}/merge")
    def merge(pid: str):
        p = load(pid)
        df = do_merge(p)
        return clean({"project": p, "chart": series_payload(df), "stats": dp.stats(df)})

    @app.get("/api/projects/{pid}/merged")
    def merged(pid: str):
        p = load(pid)
        df = merged_df(pid)
        return clean({"project": p, "chart": series_payload(df), "stats": dp.stats(df)})

    @app.get("/api/projects/{pid}/merged.csv")
    def merged_csv(pid: str):
        df = merged_df(pid)
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", load(pid)["name"])
        return Response(df.to_csv(), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{name}_merged.csv"'})

    # ---- filters & cases (issues #11, #12)
    @app.post("/api/projects/{pid}/filters/preview")
    async def filters_preview(pid: str, request: Request):
        """How many rows survive a set of filters, plus a chart of the filtered data."""
        body = await request.json()
        p = load(pid)
        df = merged_df(pid)
        filtered, info = dp.apply_filters(df, body.get("filters") or [])
        return clean({"info": info, "chart": series_payload(filtered),
                      "stats": dp.stats(filtered), "columns": list(df.columns),
                      "ops": dp.FILTER_OPS, "outlier_methods": dp.OUTLIER_METHODS})

    @app.get("/api/projects/{pid}/cases")
    def list_cases(pid: str):
        p = load(pid)
        return clean({"cases": p.get("cases", []), "filters": p.get("filters", [])})

    @app.post("/api/projects/{pid}/cases")
    async def create_case(pid: str, request: Request):
        body = await request.json()
        p = load(pid)
        case = new_case(p, body.get("name"), body.get("filters"))
        if body.get("model"):
            case["model"].update(body["model"])
        case["uses"] = [u for u in (body.get("uses") or []) if u != case["id"]]
        p.setdefault("cases", []).append(case)
        try:
            validate_case_graph(p)
        except Exception:
            p["cases"].pop()
            raise
        save(p)
        return clean(case)

    @app.get("/api/projects/{pid}/cases/chain")
    def case_chain(pid: str):
        """Dependency overview: cases as nodes, inheritance and &C references as edges."""
        p = load(pid)
        cases = p.get("cases", [])
        nodes, edges = [], []
        for number, c in enumerate(cases, start=1):
            try:
                _, _, info = compile_model(c["model"]["text"])
                refs = info.get("case_refs", [])
            except ModelError:
                refs = []
            node = {"id": c["id"], "name": c["name"], "number": number,
                    "filters": len(c.get("filters", [])),
                    "fitted": bool(c.get("fit")),
                    "stale": bool((c.get("fit") or {}).get("stale")),
                    "params": list((c.get("fit") or {}).get("params", {}).keys()),
                    "target": c["model"].get("target"), "case_refs": refs,
                    "linked_params": []}
            nodes.append(node)
            for u in c.get("uses", []):
                edges.append({"from": u, "to": c["id"], "kind": "inherit"})
            for ref in refs:
                match = _CASE_REF_RE.fullmatch(ref)
                if not match:
                    continue
                number = int(match.group(1))
                param = match.group(2)
                if 1 <= number <= len(cases):
                    source = cases[number - 1]
                    edges.append({"from": source["id"], "to": c["id"], "kind": "parameter",
                                  "ref": ref, "parameter": param})
                    node["linked_params"].append(param)
        for edge in edges:
            if edge["kind"] == "parameter":
                source_node = next(n for n in nodes if n["id"] == edge["from"])
                source_node["linked_params"].append(edge["parameter"])
        for node in nodes:
            node["linked_params"] = sorted(set(node["linked_params"]))
        deps = {c["id"]: set() for c in cases}
        for edge in edges:
            deps[edge["to"]].add(edge["from"])
        # Topological fit order: cases with no un-fitted dependencies first.
        order, seen = [], set()
        remaining = {c["id"]: c for c in cases}
        cycle = False
        while remaining:
            ready = [cid for cid in remaining
                     if all(u in seen or u not in remaining for u in deps[cid])]
            if not ready:  # keep the overview usable, but mark the cycle
                cycle = True
                ready = [next(iter(remaining))]
            for cid in ready:
                order.append(cid)
                seen.add(cid)
                del remaining[cid]
        return clean({"nodes": nodes, "edges": edges, "order": order, "cycle": cycle})

    @app.get("/api/projects/{pid}/cases/{cid}")
    def get_case(pid: str, cid: str):
        p = load(pid)
        return clean(case_entry(p, cid))

    @app.patch("/api/projects/{pid}/cases/{cid}")
    async def update_case(pid: str, cid: str, request: Request):
        body = await request.json()
        p = load(pid)
        case = case_entry(p, cid)
        before_full = json.loads(json.dumps(case))
        before = json.dumps({k: case.get(k) for k in ("filters", "uses", "model")}, sort_keys=True)
        for key in ("name", "filters", "uses"):
            if key in body:
                case[key] = body[key]
        if "model" in body:
            case["model"].update(body["model"])
        case["uses"] = [u for u in case.get("uses", []) if u != cid]
        try:
            validate_case_graph(p)
        except Exception:
            case.clear()
            case.update(before_full)
            raise
        after = json.dumps({k: case.get(k) for k in ("filters", "uses", "model")}, sort_keys=True)
        if after != before and any(k in body for k in ("filters", "uses", "model")):
            invalidate_case_fit(p, cid)
        save(p)
        return clean(case)

    @app.post("/api/projects/{pid}/cases/{cid}/model/check")
    async def case_model_check(pid: str, cid: str, request: Request):
        """Validate and optionally save one case's model without touching the project model."""
        body = await request.json()
        p = load(pid)
        case = case_entry(p, cid)
        old_model = json.loads(json.dumps(case["model"]))
        try:
            case["model"]["text"] = body.get("text", case["model"]["text"])
            validate_case_graph(p)
            s = model_summary({**p, "model": case["model"]})
            if body.get("save", True):
                old = case["model"].get("params") or {}
                case["model"]["params"] = {
                    k: {**old.get(k, {}), **v} for k, v in s["params"].items()
                }
                case["model"]["fixed"] = s["fixed"]
                if s["target"] and not case["model"].get("target"):
                    case["model"]["target"] = s["target"]
                if json.dumps(case["model"], sort_keys=True) != json.dumps(old_model, sort_keys=True):
                    invalidate_case_fit(p, cid)
                save(p)
        except Exception:
            case["model"] = old_model
            raise
        return clean(s)

    @app.delete("/api/projects/{pid}/cases/{cid}")
    def delete_case(pid: str, cid: str):
        p = load(pid)
        case_entry(p, cid)
        removed_number = case_number(p, cid)
        new_texts, affected = {}, set()
        for other in p["cases"]:
            if other["id"] == cid:
                continue
            try:
                _, _, info = compile_model(other["model"]["text"])
            except ModelError:
                info = {}
            for ref in info.get("case_refs", []):
                match = _CASE_REF_RE.fullmatch(ref)
                if match and int(match.group(1)) == removed_number:
                    raise HTTPException(400, f"Case '{other['name']}' references '{ref}'. Remove that reference before deleting this case.")
            def remap(match):
                number = int(match.group(1))
                return f"&C{number - 1}_{match.group(2)}" if number > removed_number else match.group(0)
            text = _CASE_REF_SUB.sub(remap, other["model"]["text"])
            if text != other["model"]["text"]:
                new_texts[other["id"]] = text
            if cid in (other.get("uses") or []) or other["id"] in new_texts:
                affected.add(other["id"])
        p["cases"] = [c for c in p["cases"] if c["id"] != cid]
        for c in p["cases"]:
            c["uses"] = [u for u in c.get("uses", []) if u != cid]
            if c["id"] in new_texts:
                c["model"]["text"] = new_texts[c["id"]]
        validate_case_graph(p)
        for affected_id in affected:
            invalidate_case_fit(p, affected_id)
        save(p)
        return {"ok": True}

    @app.post("/api/projects/{pid}/cases/{cid}/preview")
    async def case_preview(pid: str, cid: str):
        """Filtered data chart + filter stats for one case."""
        p = load(pid)
        case = case_entry(p, cid)
        df, info = filtered_merged_df(pid, case.get("filters", []))
        return clean({"info": info, "chart": series_payload(df), "stats": dp.stats(df),
                      "rows": len(df)})

    @app.post("/api/projects/{pid}/cases/{cid}/simulate")
    async def case_simulate(pid: str, cid: str, request: Request):
        body = await request.json()
        p = load(pid)
        case = case_entry(p, cid)
        mf = case_fitter(p, case)
        try:
            out = sim_payload(mf, body.get("mode", "free"), body.get("horizon", 1), body.get("part", "all"),
                              params=body.get("params"), row_mask=mf.case_row_mask, filter_rows=True,
                              extra=[c for c in body.get("extra", []) if c in mf.DF.columns])
        except (KeyError, TypeError) as exc:
            raise HTTPException(400, f"The model could not run: {exc}")
        out["params"] = {k: mf.constants[k] for k in mf.summary["params"]}
        out["parameters"] = {k: mf.constants[k] for k in mf.constants}
        out["filter_info"] = mf.case_filter_info
        out["inherited"] = mf.case_inherited
        out["case_refs"] = getattr(mf, "case_refs", [])
        out["case"] = {"id": cid, "name": case["name"], "number": case_number(p, cid)}
        return clean(out)

    @app.post("/api/projects/{pid}/cases/{cid}/fit")
    async def case_fit(pid: str, cid: str, request: Request):
        body = await request.json()
        p = load(pid)
        case = case_entry(p, cid)
        validate_case_fit_dependencies(p, cid)
        mf = case_fitter(p, case)
        if mf.case_filter_info["kept"] < 3:
            raise HTTPException(400, f"Case '{case['name']}' has too little data after filtering "
                                     f"({mf.case_filter_info['kept']} rows match). Loosen the filters.")
        s = mf.summary
        to_fit = [k for k, v in s["params"].items()
                  if v.get("fit", True) and case["model"]["params"].get(k, {}).get("fit", True)
                  and k not in mf.case_inherited]
        if not to_fit:
            raise HTTPException(400, "Tick at least one parameter to fit (parameters inherited from used cases are already fixed).")
        mf.setSolveList(Array=to_fit)
        method = body.get("method", "differential_evolution")
        if method not in METHODS:
            raise HTTPException(400, "Unknown method")
        bounds = {}
        for k in to_fit:
            pr = case["model"]["params"].get(k, {})
            if pr.get("lo") is not None and pr.get("hi") is not None:
                bounds[k] = [float(pr["lo"]), float(pr["hi"])]
        if len(bounds) != len(to_fit):
            if method in ("differential_evolution", "grid") or bounds:
                raise HTTPException(400, "Set a lower and upper bound for every parameter you fit.")
            bounds = None
        jid = uuid.uuid4().hex[:12]
        job = {"id": jid, "project": p["id"], "case": cid, "status": "running", "evals": 0, "best": None,
               "params": {}, "history": [], "started": time.time(), "cancel": False, "result": None,
               "error": None, "method": method, "maxiter": int(body.get("maxiter") or 100)}

        def progress(n, best, params):
            job["evals"], job["best"], job["params"] = n, best, params
            if n % 5 == 0 or n < 50:
                job["history"].append([n, best])
            return job["cancel"]

        def work():
            try:
                res = mf.fit(mf.target, method=method, bounds=bounds, metric=body.get("metric", "rmse"),
                             start=0, stop=mf.split_row, maxiter=job["maxiter"], progress=progress,
                             reset_every=None if body.get("mode", "free") == "free" else int(body.get("horizon") or 1),
                             row_mask=mf.case_row_mask[:mf.split_row])
                with PROJECT_WRITE_LOCK:
                    q = load(p["id"])
                    c = case_entry(q, cid)
                    for k, v in res["params"].items():
                        c["model"]["params"].setdefault(k, {})["value"] = v
                    res.pop("history", None)
                    c["fit"] = clean({**res, "finished": time.time(), "fitted": to_fit, "bounds": bounds,
                                      "filter_info": mf.case_filter_info, "inherited": mf.case_inherited,
                                      "case_refs": getattr(mf, "case_refs", []),
                                      "mode": body.get("mode", "free"), "horizon": int(body.get("horizon") or 1)})
                    mark_dependents_stale(q, cid)
                    save(q)
                    job["result"] = c["fit"]
                job["status"] = "cancelled" if res["cancelled"] else "done"
            except Exception as exc:
                job["status"], job["error"] = "error", str(exc)

        with JOBS_LOCK:
            JOBS[jid] = job
        threading.Thread(target=work, daemon=True).start()
        return {k: v for k, v in job.items() if k != "cancel"}

    # ---- model
    @app.post("/api/projects/{pid}/model/check")
    async def model_check(pid: str, request: Request):
        body = await request.json()
        p = load(pid)
        p["model"]["text"] = body.get("text", p["model"]["text"])
        s = model_summary(p)
        if body.get("save", True):
            p["model"]["params"] = {k: {**p["model"]["params"].get(k, {}), **v} for k, v in s["params"].items()}
            p["model"]["fixed"] = s["fixed"]
            if s["target"] and not p["model"].get("target"):
                p["model"]["target"] = s["target"]
            save(p)
        return clean(s)

    # ---- run
    @app.post("/api/projects/{pid}/simulate")
    async def simulate(pid: str, request: Request):
        body = await request.json()
        p = load(pid)
        try:
            if body.get("multi_case"):
                return clean(multi_case_prediction(p, body))
            cid = body.get("case")
            if cid:
                case = case_entry(p, cid)
                mf, out = case_prediction(p, case, body, body.get("data_scope", "case"))
                return clean(out)
            scope = body.get("data_scope", "project")
            if scope == "case":
                scope = "project"
            base, _, _ = _prediction_scope(p, None, scope)
            df = prediction_frame(p, body, base_df=base)
            mf = build_fitter(p, df_override=df)
            strict = bool(df.attrs.get("strict_inputs"))
            out = sim_payload(mf, body.get("mode", "free"), body.get("horizon", 1),
                              "all" if strict else body.get("part", "all"),
                              extra=[c for c in body.get("extra", []) if c in mf.DF.columns],
                              row_mask=None, filter_rows=False, include_split=not strict)
        except (KeyError, TypeError) as exc:
            raise HTTPException(400, f"The model could not run: {exc}")
        out["params"] = {k: mf.constants[k] for k in mf.summary["params"]}
        out["parameters"] = {k: mf.constants[k] for k in mf.constants}
        out["case_refs"] = getattr(mf, "case_refs", [])
        out["data_scope"] = scope
        return clean(out)

    @app.get("/api/projects/{pid}/simulate.csv")
    def simulate_csv(pid: str, mode: str = "free", horizon: int = 1, part: str = "all"):
        p = load(pid)
        mf = build_fitter(p)
        n = len(mf.DF)
        start, stop = {"train": (0, mf.split_row), "test": (mf.split_row - 1, n)}.get(part, (0, n))
        r = mf.run(start=start, stop=stop, err=mf.target, reset_every=None if mode == "free" else max(1, horizon))
        out = pd.DataFrame({"measured_" + mf.target: r["measured"], "model_" + mf.target: r[mf.target],
                            "residual": r["residual"]}, index=mf.time_index[start:stop])
        for k in mf.lambdaDict:
            if k != mf.target:
                out[k] = r[k]
        out["set"] = np.where(np.arange(start, stop) < mf.split_row, "train", "test")
        out.index.name = "time"
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", p["name"])
        return Response(out.to_csv(), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{name}_{mode}_{part}.csv"'})

    @app.post("/api/projects/{pid}/fit")
    async def fit(pid: str, request: Request):
        body = await request.json()
        job = start_fit(load(pid), body)
        return {k: v for k, v in job.items() if k != "cancel"}

    @app.get("/api/jobs/{jid}")
    def job_status(jid: str):
        job = JOBS.get(jid)
        if not job:
            raise HTTPException(404, "Unknown job")
        out = {k: v for k, v in job.items() if k != "cancel"}
        out["elapsed"] = time.time() - job["started"]
        return clean(out)

    @app.post("/api/jobs/{jid}/cancel")
    def job_cancel(jid: str):
        job = JOBS.get(jid)
        if not job:
            raise HTTPException(404, "Unknown job")
        job["cancel"] = True
        return {"ok": True}

    @app.post("/api/projects/{pid}/sweep")
    async def sweep(pid: str, request: Request):
        body = await request.json()
        p = load(pid)
        mf = build_fitter(p)
        names = [k for k in mf.summary["params"]]
        mf.setSolveList(Array=names)
        out = {}
        for name in body.get("names") or names:
            v = float(mf.constants[name])
            pr = p["model"]["params"].get(name, {})
            lo = float(pr["lo"]) if pr.get("lo") is not None else v * 0.5
            hi = float(pr["hi"]) if pr.get("hi") is not None else v * 1.5
            lo, hi = max(lo, v - (hi - lo) * 0.5), min(hi, v + (hi - lo) * 0.5)
            xs, ys = mf.sweep(name, lo, hi, mf.target, n=31, metric="rmse", stop=mf.split_row)
            out[name] = {"x": xs, "y": ys, "value": v}
        return clean(out)

    @app.post("/api/projects/{pid}/cases/{cid}/sweep")
    async def case_sweep(pid: str, cid: str, request: Request):
        body = await request.json()
        p = load(pid)
        case = case_entry(p, cid)
        mf = case_fitter(p, case)
        names = [k for k in mf.summary["params"]]
        mf.setSolveList(Array=names)
        out = {}
        for name in body.get("names") or names:
            v = float(mf.constants[name])
            pr = case["model"]["params"].get(name, {})
            lo = float(pr["lo"]) if pr.get("lo") is not None else v * 0.5
            hi = float(pr["hi"]) if pr.get("hi") is not None else v * 1.5
            lo, hi = max(lo, v - (hi - lo) * 0.5), min(hi, v + (hi - lo) * 0.5)
            mask = getattr(mf, "case_row_mask", None)
            xs, ys = mf.sweep(name, lo, hi, mf.target, n=31, metric="rmse", stop=mf.split_row,
                              row_mask=None if mask is None else mask[:mf.split_row])
            out[name] = {"x": xs, "y": ys, "value": v}
        return clean(out)

    # ---- import / export
    @app.get("/api/projects/{pid}/export")
    def export(pid: str):
        p = load(pid)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("project.json", json.dumps(p, indent=1, default=_json_default))
            for f in p["files"]:
                z.writestr(f"files/{f['id']}", file_bytes(pid, f["id"]))
            for i, case in enumerate(p.get("cases", []), start=1):
                z.writestr(f"cases/case_{i}.json", json.dumps(case, indent=1, default=_json_default))
                z.writestr(f"cases/case_{i}.txt", case["model"]["text"])
            mfile = pdir(pid) / "merged.pkl"
            if mfile.exists():
                z.writestr("merged.csv", pd.read_pickle(mfile).to_csv())
            params = {k: v.get("value") for k, v in p["model"]["params"].items()}
            z.writestr("model.txt", p["model"]["text"])
            z.writestr("parameters.json", json.dumps({**params, **p["model"].get("fixed", {})}, indent=1))
            z.writestr("run_with_python.py", SCRIPT_TEMPLATE)
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", p["name"])
        return Response(buf.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{name}.fimufit.zip"'})

    @app.post("/api/import")
    async def import_project(file: UploadFile = File(...)):
        raw = await file.read()
        try:
            z = zipfile.ZipFile(io.BytesIO(raw))
            p = json.loads(z.read("project.json"))
            if not p.get("cases"):
                case_files = sorted(n for n in z.namelist() if re.fullmatch(r"cases/case_\d+\.json", n))
                if case_files:
                    p["cases"] = [json.loads(z.read(n)) for n in case_files]
        except Exception:
            raise HTTPException(400, "This is not a fimufit project file (.fimufit.zip).")
        p["id"] = uuid.uuid4().hex[:12]
        p.setdefault("cases", [])
        try:
            validate_case_graph(p)
        except HTTPException as exc:
            raise HTTPException(400, f"Invalid case dependencies in project file: {exc.detail}")
        d = home() / "projects" / p["id"]
        (d / "files").mkdir(parents=True)
        for f in p["files"]:
            (d / "files" / re.sub(r"[^a-z0-9]", "", f["id"])).write_bytes(z.read(f"files/{f['id']}"))
        save(p)
        if p["files"]:
            try:
                do_merge(p)
            except HTTPException:
                pass
        return load(p["id"])

    # ---- static UI
    import plotly
    plotly_js = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"

    @app.get("/vendor/plotly.min.js")
    def plotly_bundle():
        return FileResponse(plotly_js, media_type="application/javascript",
                            headers={"Cache-Control": "max-age=86400"})

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def apply_example_mapping(p):
    """Name the example columns like the model expects, with the unit conversions a user would do."""
    plan = {"T": ("Tenv", 0.1), "Q": ("Psol", 10000 / 3600), "STN": (None, 1),
            "Binnentemperatuur (°C)": ("Tobj", 1), "RV (%)": (None, 1), "Batterij": (None, 1),
            "sensor.heater_power": ("Pe", 1)}
    for f in p["files"]:
        for col, m in f["mapping"].items():
            if col in plan:
                m["target"], m["scale"] = plan[col][0], plan[col][1]
    p["targets"], p["order"] = {}, []
    sync_targets(p)
    p["order"] = ["Tobj", "Tenv", "Psol", "Pe"]


SCRIPT_TEMPLATE = r'''"""Re-run this fimufit project without the web UI.

Install fimufit, extract this zip, then run ``python run_with_python.py``.
Project filters and each case's filters are applied to merged.csv. Cases run in
dependency order and results are written to results/*.csv.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from mufit import MultiFitter
from mufit.dataprep import apply_filters
from mufit.model import compile_model

ROOT = Path(__file__).resolve().parent
project = json.loads((ROOT / "project.json").read_text(encoding="utf-8"))
data = pd.read_csv(ROOT / "merged.csv", index_col=0, parse_dates=True)
data.index = pd.to_datetime(data.index)
dt = (data.index[1] - data.index[0]).total_seconds() if len(data) > 1 else 60
project_data, _ = apply_filters(data, project.get("filters") or [])
cases = project.get("cases") or []
case_by_id = {case["id"]: case for case in cases}
CASE_REF = re.compile(r"^&C(\d+)_([A-Za-z_][A-Za-z0-9_]*)$")


def case_dependencies(case):
    _, _, info = compile_model(case["model"]["text"])
    deps = set(case.get("uses") or [])
    for ref in info.get("case_refs", []):
        match = CASE_REF.fullmatch(ref)
        if not match:
            raise ValueError(f"Invalid case reference '{ref}'")
        number = int(match.group(1))
        if not 1 <= number <= len(cases):
            raise ValueError(f"Case reference '{ref}' points to a missing case")
        deps.add(cases[number - 1]["id"])
    deps.discard(case["id"])
    return deps


def ordered_cases():
    order, visiting, visited = [], set(), set()

    def visit(case):
        cid = case["id"]
        if cid in visiting:
            raise ValueError("Case dependencies contain a cycle")
        if cid in visited:
            return
        visiting.add(cid)
        for dep in case_dependencies(case):
            if dep not in case_by_id:
                raise ValueError(f"Unknown case dependency '{dep}'")
            visit(case_by_id[dep])
        visiting.remove(cid)
        visited.add(cid)
        order.append(case)

    for case in cases:
        visit(case)
    return order


def case_value(case, param):
    fit = case.get("fit") or {}
    if fit and not fit.get("stale"):
        if param in (fit.get("params") or {}):
            return float(fit["params"][param])
        if param in (fit.get("inherited") or {}):
            return float(fit["inherited"][param])
    params = case["model"].get("params") or {}
    if param in params:
        return float(params[param].get("value", 1.0))
    fixed = case["model"].get("fixed") or {}
    if param in fixed:
        return float(fixed[param])
    raise ValueError(f"Case '{case['name']}' has no parameter or constant '{param}'")


def constants_for(model, info, case=None):
    params = model.get("params") or {}
    fixed = model.get("fixed") or {}
    consts = {name: params.get(name, {}).get("value", 1.0) for name in info["fit"]}
    consts.update({name: fixed.get(name, 1.0) for name in info["fixed"]})
    if case:
        for used_id in case.get("uses") or []:
            used = case_by_id[used_id]
            fit = used.get("fit") or {}
            if fit and not fit.get("stale"):
                consts.update(fit.get("inherited") or {})
                consts.update(fit.get("params") or {})
    for ref in info.get("case_refs", []):
        match = CASE_REF.fullmatch(ref)
        if not match:
            raise ValueError(f"Invalid case reference '{ref}'")
        number = int(match.group(1))
        if not 1 <= number <= len(cases):
            raise ValueError(f"Case reference '{ref}' points to a missing case")
        consts[ref] = case_value(cases[number - 1], match.group(2))
    return consts


def target_for(model, info, df):
    targets = [name for name in info["outputs"] if name in df.columns]
    target = model.get("target")
    if target in targets:
        return target
    states = [name for name in info["states"] if name in targets]
    if states:
        return states[0]
    if targets:
        return targets[0]
    raise ValueError("No equation has the same name as a measured data column")


def run_one(label, model, df, case=None, row_mask=None):
    _, _, info = compile_model(model["text"])
    mask = None
    if row_mask is not None:
        mask = row_mask.reindex(df.index, fill_value=False) if isinstance(row_mask, pd.Series) \
            else pd.Series(row_mask, index=df.index)
    need = [name for name in info["inputs"] if name != "dt"]
    if need:
        complete = df[need].notna().all(axis=1)
        if not complete.any():
            raise ValueError("No rows have all required model inputs")
        first, last = complete.idxmax(), complete[::-1].idxmax()
        df = df.loc[first:last].copy()
        if mask is not None:
            mask = mask.reindex(df.index, fill_value=False)
        df[need] = df[need].ffill().bfill()
    if len(df) < 3 or (mask is not None and int(mask.sum()) < 3):
        raise ValueError("Too little data where all model inputs are available")
    target = target_for(model, info, df)
    mf = MultiFitter(model=model["text"])
    mf.dt = dt
    mf.loadData(df.reset_index(drop=True))
    mf.time_index = df.index
    mf.loadConstants(constants_for(model, info, case))
    initial = {k: v for k, v in (model.get("initial") or {}).items() if v is not None}
    if initial:
        mf.loadPredictors(initial)
    mf.target = target
    owner = case if case is not None else project
    fit = owner.get("fit") or {}
    reset_every = None if fit.get("mode", "free") == "free" else max(1, int(fit.get("horizon") or 1))
    result = mf.run(err=target, outputs=list(mf.lambdaDict), reset_every=reset_every,
                    row_mask=None if mask is None else mask.to_numpy(dtype=bool))
    residual = result["residual"]
    finite = np.isfinite(residual)
    rmse = float(np.sqrt(np.mean(residual[finite] ** 2))) if finite.any() else None
    rows = int(mask.sum()) if mask is not None else len(df)
    print(f"{label}: rows={rows} target={target} RMSE={rmse:.6g}" if rmse is not None
          else f"{label}: rows={rows} target={target} RMSE=unavailable")
    if not result["ok"]:
        print(f"  warning: the model reported a numeric failure")
    out = pd.DataFrame({name: result[name] for name in mf.lambdaDict}, index=df.index)
    out["measured_" + target] = result["measured"]
    out["residual"] = residual
    if mask is not None:
        out = out.loc[mask.to_numpy(dtype=bool)]
    return out


def main():
    if not (ROOT / "merged.csv").exists():
        raise SystemExit("merged.csv is missing; merge the project data before exporting")
    if not cases:
        out = run_one("project", project["model"], project_data)
        destination = ROOT / "results" / "project.csv"
        destination.parent.mkdir(exist_ok=True)
        out.to_csv(destination)
        print(f"Wrote {destination}")
        return
    errors = []
    for case in ordered_cases():
        number = next(i for i, item in enumerate(cases, 1) if item["id"] == case["id"])
        label = f"C{number} · {case['name']}"
        try:
            case_data, _ = apply_filters(project_data, case.get("filters") or [])
            case_mask = project_data.index.isin(case_data.index)
            out = run_one(label, case["model"], project_data, case, row_mask=case_mask)
            destination = ROOT / "results" / f"case_{number}.csv"
            destination.parent.mkdir(exist_ok=True)
            out.to_csv(destination)
            print(f"Wrote {destination}")
        except Exception as exc:
            errors.append(label)
            print(f"{label}: ERROR: {exc}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
'''

app = None


def get_app():
    global app
    if app is None:
        app = create_app()
    return app
