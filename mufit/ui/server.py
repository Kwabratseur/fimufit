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


def case_entry(p, cid):
    for c in p.get("cases", []):
        if c["id"] == cid:
            return c
    raise HTTPException(404, "Unknown case")


def filtered_merged_df(pid, filters):
    """The merged dataset with row filters applied."""
    df = merged_df(pid)
    if not filters:
        return df, {"kept": len(df), "removed": 0, "per_filter": []}
    return dp.apply_filters(df, filters)


def case_fitter(p, case, extra_constants=None):
    """MultiFitter for one case. The simulation runs on the FULL merged dataset (preserving
    time continuity for state-space models); the case's filters produce a row_mask so only
    matching rows count toward the fit score. Fitted parameters from cases in "uses" are
    loaded as fixed constants (parameter inheritance)."""
    df = merged_df(p["id"])
    filters = case.get("filters", [])
    mask = dp.filter_mask(df, filters)
    finfo = {"kept": int(mask.sum()), "removed": int((~mask).sum()), "per_filter": []}
    inherited = {}
    for used_id in case.get("uses", []):
        used = case_entry(p, used_id)
        if used.get("fit") and used["fit"].get("params"):
            inherited.update(used["fit"]["params"])
    if extra_constants:
        inherited.update(extra_constants)
    mf = build_fitter(p, model_override=case["model"])
    if inherited:
        mf.loadConstants(inherited)
    mf.case_filter_info = finfo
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
        params[name] = {"value": old.get("value", 1.0), "lo": old.get("lo"), "hi": old.get("hi"), "fit": True}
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
            "targets": targets, "target": target, "params": params, "fixed": fixed,
            "no_initial": no_initial, "warnings": warnings, "columns": cols}


def build_fitter(p, params=None, model_override=None, df_override=None):
    """MultiFitter with the project's model, parameters and merged data (cleaned for simulation).

    model_override  use this model dict instead of p["model"] (for cases)
    df_override     use this DataFrame instead of the merged data (for filtered cases)
    """
    df = df_override if df_override is not None else merged_df(p["id"])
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
        data[need] = data[need].ffill().bfill()
    if len(data) < 3:
        raise HTTPException(400, "Too little data where all model inputs are available.")
    mf.dt = float(df.attrs.get("interval") or (p.get("merged") or {}).get("interval") or 60)
    mf.loadData(data.reset_index(drop=True))
    mf.time_index = data.index
    consts = {k: v["value"] for k, v in s["params"].items()}
    consts.update(s["fixed"])
    if params:
        consts.update(params)
    mf.loadConstants(consts)
    init = {k: v for k, v in (m.get("initial") or {}).items() if v is not None}
    if init:
        mf.loadPredictors(init)
    mf.target = s["target"]
    mf.summary = s
    split = float(p.get("split") or 0.7)
    mf.split_row = max(2, min(len(data) - 2, int(round(len(data) * split))))
    return mf


def sim_payload(mf, mode="free", horizon=1, part="all", params=None, extra=None):
    n = len(mf.DF)
    start, stop = {"train": (0, mf.split_row), "test": (mf.split_row - 1, n)}.get(part, (0, n))
    reset = None if mode == "free" else max(1, int(horizon))
    outs = list(mf.lambdaDict)
    r = mf.run(params=params, start=start, stop=stop, err=mf.target, reset_every=reset, outputs=outs)
    tidx = mf.time_index[start:stop]
    frame = pd.DataFrame({k: r[k] for k in outs}, index=tidx)
    frame["__measured"] = r["measured"]
    frame["__residual"] = r["residual"]
    cols = [mf.target, "__measured", "__residual"] + [o for o in outs if o != mf.target] + (extra or [])
    for e in extra or []:
        frame[e] = mf.DF[e].to_numpy()[start:stop]
    payload = series_payload(frame, cols)
    m_all = metrics(r["measured"][1:], r[mf.target][1:])
    out = {"chart": payload, "metrics": m_all, "ok": r["ok"], "target": mf.target, "start": start, "stop": stop,
           "split_time": str(mf.time_index[mf.split_row - 1]), "outputs": outs}
    if part == "all":
        out["metrics_train"] = metrics(r["measured"][1:mf.split_row], r[mf.target][1:mf.split_row])
        out["metrics_test"] = metrics(r["measured"][mf.split_row:], r[mf.target][mf.split_row:])
    return out


# ---------------------------------------------------------------------- jobs
JOBS = {}
JOBS_LOCK = threading.Lock()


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
            q = load(p["id"])
            for k, v in res["params"].items():
                q["model"]["params"].setdefault(k, {})["value"] = v
            res.pop("history", None)
            q["fit"] = clean({**res, "finished": time.time(), "fitted": to_fit, "bounds": bounds})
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
        p = new_project(body.get("name"))
        if body.get("example"):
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
        save(p)
        return clean(case)

    @app.get("/api/projects/{pid}/cases/chain")
    def case_chain(pid: str):
        """Dependency overview: cases as nodes, parameter inheritance as edges.
        Returns nodes (top to bottom = fit order) and edges for a rotated diagram."""
        p = load(pid)
        cases = p.get("cases", [])
        nodes = [{"id": c["id"], "name": c["name"],
                  "filters": len(c.get("filters", [])),
                  "fitted": bool(c.get("fit")),
                  "params": list((c.get("fit") or {}).get("params", {}).keys()),
                  "target": c["model"].get("target")} for c in cases]
        edges = []
        for c in cases:
            for u in c.get("uses", []):
                edges.append({"from": u, "to": c["id"]})
        # topological fit order: cases with no un-fitted dependencies first
        order, seen = [], set()
        remaining = {c["id"]: c for c in cases}
        while remaining:
            ready = [cid for cid, c in remaining.items()
                     if all(u in seen or u not in remaining for u in c.get("uses", []))]
            if not ready:  # cycle: just take the first
                ready = [next(iter(remaining))]
            for cid in ready:
                order.append(cid)
                seen.add(cid)
                del remaining[cid]
        return clean({"nodes": nodes, "edges": edges, "order": order})

    @app.get("/api/projects/{pid}/cases/{cid}")
    def get_case(pid: str, cid: str):
        p = load(pid)
        return clean(case_entry(p, cid))

    @app.patch("/api/projects/{pid}/cases/{cid}")
    async def update_case(pid: str, cid: str, request: Request):
        body = await request.json()
        p = load(pid)
        case = case_entry(p, cid)
        for key in ("name", "filters", "uses"):
            if key in body:
                case[key] = body[key]
        if "model" in body:
            case["model"].update(body["model"])
        case["uses"] = [u for u in case.get("uses", []) if u != cid]
        save(p)
        return clean(case)

    @app.delete("/api/projects/{pid}/cases/{cid}")
    def delete_case(pid: str, cid: str):
        p = load(pid)
        case_entry(p, cid)
        p["cases"] = [c for c in p["cases"] if c["id"] != cid]
        for c in p["cases"]:  # remove references to the deleted case
            c["uses"] = [u for u in c.get("uses", []) if u != cid]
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
            out = sim_payload(mf, body.get("mode", "free"), body.get("horizon", 1), body.get("part", "all"))
        except (KeyError, TypeError) as exc:
            raise HTTPException(400, f"The model could not run: {exc}")
        out["params"] = {k: mf.constants[k] for k in mf.summary["params"]}
        out["filter_info"] = mf.case_filter_info
        out["inherited"] = mf.case_inherited
        return clean(out)

    @app.post("/api/projects/{pid}/cases/{cid}/fit")
    async def case_fit(pid: str, cid: str, request: Request):
        body = await request.json()
        p = load(pid)
        case = case_entry(p, cid)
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
                q = load(p["id"])
                c = case_entry(q, cid)
                for k, v in res["params"].items():
                    c["model"]["params"].setdefault(k, {})["value"] = v
                res.pop("history", None)
                c["fit"] = clean({**res, "finished": time.time(), "fitted": to_fit, "bounds": bounds,
                                  "filter_info": mf.case_filter_info, "inherited": mf.case_inherited})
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
        mf = build_fitter(p)
        try:
            out = sim_payload(mf, body.get("mode", "free"), body.get("horizon", 1), body.get("part", "all"),
                              extra=[c for c in body.get("extra", []) if c in mf.DF.columns])
        except (KeyError, TypeError) as exc:
            raise HTTPException(400, f"The model could not run: {exc}")
        out["params"] = {k: mf.constants[k] for k in mf.summary["params"]}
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

    # ---- import / export
    @app.get("/api/projects/{pid}/export")
    def export(pid: str):
        p = load(pid)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("project.json", json.dumps(p, indent=1, default=_json_default))
            for f in p["files"]:
                z.writestr(f"files/{f['id']}", file_bytes(pid, f["id"]))
            mfile = pdir(pid) / "merged.pkl"
            if mfile.exists():
                z.writestr("merged.csv", pd.read_pickle(mfile).to_csv())
            params = {k: v.get("value") for k, v in p["model"]["params"].items()}
            z.writestr("model.txt", p["model"]["text"])
            z.writestr("parameters.json", json.dumps({**params, **p["model"].get("fixed", {})}, indent=1))
            z.writestr("run_with_python.py", SCRIPT_TEMPLATE.format(target=p["model"].get("target")))
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", p["name"])
        return Response(buf.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{name}.fimufit.zip"'})

    @app.post("/api/import")
    async def import_project(file: UploadFile = File(...)):
        raw = await file.read()
        try:
            z = zipfile.ZipFile(io.BytesIO(raw))
            p = json.loads(z.read("project.json"))
        except Exception:
            raise HTTPException(400, "This is not a fimufit project file (.fimufit.zip).")
        p["id"] = uuid.uuid4().hex[:12]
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


SCRIPT_TEMPLATE = '''"""Re-run this project without the UI:  pip install fimufit  then  python run_with_python.py"""
import json
import pandas as pd
from mufit import MultiFitter

model = open("model.txt").read()
params = json.load(open("parameters.json"))
data = pd.read_csv("merged.csv", index_col=0, parse_dates=True)
dt = (data.index[1] - data.index[0]).total_seconds()

mf = MultiFitter(model=model)
mf.dt = dt
mf.loadData(data.ffill().bfill().reset_index(drop=True))
mf.loadConstants(params)
result = mf.run(err="{target}")
print("RMSE:", ((result["residual"][1:] ** 2).mean()) ** 0.5)
'''

app = None


def get_app():
    global app
    if app is None:
        app = create_app()
    return app
