"""! @brief CSV import, cleaning and merging for MultiFitter.

The goal: drop in any number of CSV exports (data loggers, Home Assistant, KNMI weather,
spreadsheets with Dutch decimal commas, ...) and end up with one DataFrame on a common
time grid, with the column names the model expects.

Pipeline per file:   sniff()  -> read()  -> to_series()   (settings live in a plain dict)
Then for all files:  merge()  -> one DataFrame on a regular time grid
"""
import csv
import io
import re

import numpy as np
import pandas as pd

ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")
DELIMS = [",", ";", "\t", "|"]
TIME_HINTS = re.compile(r"(time|date|datum|tijd|timestamp|last_changed|last_updated|^ts$|^t$|yyyymmdd)", re.I)
LONG_KEYS = ("entity_id", "sensor", "name", "tag", "variable", "channel")
LONG_VALUES = ("state", "value", "waarde", "val")
AGGS = ("mean", "sum", "last", "first", "max", "min", "median")
FILLS = ("interpolate", "ffill", "none")
TRANSFORMS = ("none", "diff", "rate")
FILTER_OPS = ("<", "<=", ">", ">=", "==", "!=", "between", "outlier_z", "outlier_iqr", "outlier_mad")
OUTLIER_METHODS = ("outlier_z", "outlier_iqr", "outlier_mad")


def decode(raw):
    """! Decode bytes trying common encodings; returns (text, encoding)."""
    for enc in ENCODINGS:
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace"), "latin-1"


def _field_counts(lines, delim):
    return [len(next(csv.reader([ln], delimiter=delim))) if ln.strip() else 0 for ln in lines]


def sniff(raw):
    """! Guess how to read a CSV file.

    @return dict with encoding, delimiter, decimal, skiprows (lines before the header),
            comment prefix stripped from the header, and layout ("wide" or "long").
    """
    text, enc = decode(raw)
    lines = text.splitlines()[:400]
    # delimiter: the one giving the most consistent, >1 field count over the data lines
    best = (",", -1)
    for d in DELIMS:
        counts = [c for c in _field_counts(lines[-200:], d) if c]
        if not counts:
            continue
        mode = max(set(counts), key=counts.count)
        consistency = counts.count(mode) / len(counts)
        quality = consistency * (mode if mode > 1 else 0)
        if quality > best[1]:
            best = (d, quality)
    delim = best[0]
    counts = _field_counts(lines, delim)
    data_counts = [c for c in counts[-200:] if c]
    mode = max(set(data_counts), key=data_counts.count) if data_counts else 1
    # header = first line (from the top) with the data field count; skip comments/metadata before it
    skip = 0
    for i, c in enumerate(counts):
        if c == mode:
            skip = i
            break
    header_line = lines[skip] if lines else ""
    comment = "#" if header_line.lstrip().startswith("#") else None
    # decimal comma: values like 12,5 when the delimiter is not a comma
    sample = "\n".join(lines[skip + 1: skip + 200])
    decimal = "."
    if delim != "," and re.search(r"(?<![\d.])-?\d+,\d+(?![\d,])", sample) and not re.search(r"\d\.\d", sample):
        decimal = ","
    cols = [c.strip().lstrip("#").strip() for c in next(csv.reader([header_line], delimiter=delim))] if header_line else []
    lower = [c.lower() for c in cols]
    layout, long_key, long_value = "wide", None, None
    k = next((c for c, l in zip(cols, lower) if l in LONG_KEYS), None)
    v = next((c for c, l in zip(cols, lower) if l in LONG_VALUES), None)
    if k and v and len(cols) <= 5:
        layout, long_key, long_value = "long", k, v
    return {"encoding": enc, "delimiter": delim, "decimal": decimal, "skiprows": skip,
            "header_comment": comment, "layout": layout, "long_key": long_key, "long_value": long_value}


def _dedupe(names):
    seen, out = {}, []
    for n in names:
        n = n or "column"
        if n in seen:
            seen[n] += 1
            out.append(f"{n}_{seen[n]}")
        else:
            seen[n] = 0
            out.append(n)
    return out


def read(raw, settings):
    """! Read a CSV into a DataFrame of strings/numbers with clean, unique column names."""
    text, _ = decode(raw) if settings.get("encoding") is None else (raw.decode(settings["encoding"], errors="replace"), None)
    lines = text.splitlines()
    skip = int(settings.get("skiprows") or 0)
    body = "\n".join(lines[skip:])
    df = pd.read_csv(io.StringIO(body), sep=settings.get("delimiter", ","), dtype=str,
                     skipinitialspace=True, engine="python", on_bad_lines="skip")
    df.columns = _dedupe([str(c).strip().lstrip("#").strip() for c in df.columns])
    df = df.apply(lambda s: s.str.strip() if not pd.api.types.is_numeric_dtype(s) else s)
    df = df.dropna(how="all")
    if settings.get("layout") == "long" and settings.get("long_key") and settings.get("long_value"):
        tcol = detect_time(df)["column"]
        if tcol:
            key, val = settings["long_key"], settings["long_value"]
            df = df[[tcol, key, val]].copy()
            df = df.pivot_table(index=tcol, columns=key, values=val, aggfunc="last").reset_index()
            df.columns.name = None
            df = df.sort_values(tcol)
    return df.reset_index(drop=True)


def to_number(s, decimal="."):
    """! Convert a text column to floats; handles decimal commas, thousands separators,
    units glued to the number ('21.5 °C') and on/off style states."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce")
    t = s.astype(object).where(s.notna(), "").astype(str).str.strip()
    t = t.replace({"on": "1", "off": "0", "true": "1", "false": "0", "On": "1", "Off": "0",
                   "True": "1", "False": "0", "unavailable": "", "unknown": "", "None": "", "nan": ""})
    if decimal == ",":
        t = t.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    t = t.str.extract(r"(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", expand=False)
    return pd.to_numeric(t, errors="coerce")


def numeric_ratio(s, decimal="."):
    ok = s.notna() & (s.astype(str).str.strip() != "")
    if ok.sum() == 0:
        return 0.0
    return float(to_number(s[ok], decimal).notna().mean())


def detect_time(df):
    """! Pick the most likely time column and how to parse it.

    @return {"mode": "auto"|"knmi"|"unix_s"|"unix_ms"|"row", "column": str|None, "column2": str|None,
             "dayfirst": bool}
    """
    cols = list(df.columns)
    lower = {c: c.lower() for c in cols}
    # KNMI hourly: YYYYMMDD + HH (hour 1-24)
    ymd = next((c for c in cols if lower[c] == "yyyymmdd"), None)
    hh = next((c for c in cols if lower[c] == "hh"), None)
    if ymd:
        return {"mode": "knmi" if hh else "format", "column": ymd, "column2": hh,
                "format": "%Y%m%d", "dayfirst": False}
    candidates = [c for c in cols if TIME_HINTS.search(c)] + [c for c in cols if not TIME_HINTS.search(c)]
    for c in candidates[:12]:
        s = df[c].dropna().astype(str).head(300)
        if s.empty:
            continue
        if s.str.fullmatch(r"\d{10}(\.\d+)?").mean() > 0.9:
            return {"mode": "unix_s", "column": c, "column2": None, "dayfirst": False}
        if s.str.fullmatch(r"\d{13}").mean() > 0.9:
            return {"mode": "unix_ms", "column": c, "column2": None, "dayfirst": False}
        if s.str.fullmatch(r"-?\d+([.,]\d+)?").mean() > 0.5:
            continue  # plain numbers are data, not time
        dayfirst = guess_dayfirst(s)
        parsed = _parse_auto(s, dayfirst)
        if parsed.notna().mean() > 0.8:
            return {"mode": "auto", "column": c, "column2": None, "dayfirst": dayfirst}
    return {"mode": "row", "column": None, "column2": None, "dayfirst": False}


def guess_dayfirst(s):
    """! dd-mm-yyyy or mm-dd-yyyy? Decide on values above 12, else on which reading gives a
    steadily increasing time axis (logs are written in time order)."""
    m = s.str.extract(r"^(\d{1,2})[-/.](\d{1,2})[-/.]\d{2,4}")
    if m[0].isna().all():
        return False  # ISO style yyyy-mm-dd: dayfirst does not apply
    a, b = pd.to_numeric(m[0], errors="coerce"), pd.to_numeric(m[1], errors="coerce")
    if (a > 12).any():
        return True
    if (b > 12).any():
        return False
    def backsteps(df_):
        t = _parse_auto(s, df_).dropna()
        return int((t.diff().dt.total_seconds() < 0).sum()), float(t.diff().dt.total_seconds().abs().median() or 0)
    d1, d0 = backsteps(True), backsteps(False)
    return d1 <= d0


def _parse_auto(s, dayfirst=False):
    try:
        out = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst, format="mixed", utc=True)
    except (TypeError, ValueError):
        out = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst, utc=True)
    return out


def parse_time(df, tcfg):
    """! Build a datetime index (UTC, naive) or a numeric index from the time settings."""
    mode = tcfg.get("mode", "auto")
    col = tcfg.get("column")
    if mode == "row" or not col or col not in df.columns:
        start = pd.Timestamp(tcfg.get("start") or "2000-01-01")
        step = float(tcfg.get("interval") or 60)
        return pd.DatetimeIndex(start + pd.to_timedelta(np.arange(len(df)) * step, unit="s"))
    s = df[col].astype(str).str.strip()
    if mode == "unix_s":
        t = pd.to_datetime(pd.to_numeric(s, errors="coerce"), unit="s", utc=True)
    elif mode == "unix_ms":
        t = pd.to_datetime(pd.to_numeric(s, errors="coerce"), unit="ms", utc=True)
    elif mode == "knmi":
        d = pd.to_datetime(s, format="%Y%m%d", errors="coerce")
        h = pd.to_numeric(df[tcfg["column2"]], errors="coerce") if tcfg.get("column2") in df.columns else 0
        t = (d + pd.to_timedelta(h, unit="h")).dt.tz_localize("UTC")
    elif mode == "format" and tcfg.get("format"):
        if tcfg.get("column2") in df.columns:
            s = s + " " + df[tcfg["column2"]].astype(str).str.strip()
        t = pd.to_datetime(s, format=tcfg["format"], errors="coerce")
        t = t.dt.tz_localize(tcfg.get("tz") or "UTC", ambiguous="NaT", nonexistent="NaT") if t.dt.tz is None else t
    else:
        if tcfg.get("column2") in df.columns:
            s = s + " " + df[tcfg["column2"]].astype(str).str.strip()
        t = _parse_auto(s, bool(tcfg.get("dayfirst")))
        if tcfg.get("tz") and tcfg["tz"] != "UTC":
            # timestamps without zone info were read as UTC; reinterpret them as local time
            naive = pd.to_datetime(s, errors="coerce", dayfirst=bool(tcfg.get("dayfirst")), format="mixed")
            if getattr(naive.dt, "tz", None) is None:
                t = naive.dt.tz_localize(tcfg["tz"], ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    t = pd.DatetimeIndex(t)
    if t.tz is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    if tcfg.get("shift_hours"):
        t = t + pd.Timedelta(hours=float(tcfg["shift_hours"]))
    return t


def inspect(raw, name="file.csv"):
    """! Everything the UI needs to show a freshly uploaded file.

    @return {"settings", "time", "columns": [{name, numeric, sample}], "rows", "preview"}
    """
    settings = sniff(raw)
    df = read(raw, settings)
    tcfg = detect_time(df)
    columns = []
    for c in df.columns:
        if c in (tcfg.get("column"), tcfg.get("column2")):
            continue
        ratio = numeric_ratio(df[c].head(500), settings["decimal"])
        sample = df[c].dropna().astype(str).head(3).tolist()
        nums = to_number(df[c].head(2000), settings["decimal"]).dropna()
        constant = bool(len(nums) > 5 and nums.nunique() == 1)
        columns.append({"name": c, "numeric": ratio > 0.5, "ratio": ratio, "sample": sample,
                        "constant": constant})
    return {"name": name, "settings": settings, "time": tcfg, "columns": columns, "rows": len(df),
            "headers": list(df.columns), "preview": df.head(8).fillna("").astype(str).values.tolist()}


def default_mapping(columns):
    """! Initial column mapping: every numeric column maps to its own (cleaned) name."""
    out = {}
    for c in columns:
        clean = re.sub(r"\W+", "_", c["name"].split("(")[0].strip()).strip("_")
        if clean and clean[0].isdigit():
            clean = "c_" + clean
        keep = c["numeric"] and not c.get("constant")
        out[c["name"]] = {"target": clean if keep else None, "scale": 1.0, "offset": 0.0}
    return out


def source_series(raw, fcfg, only=None):
    """! Every mapped column of one file as its own Series, after unit conversion and time shift.

    Mapping entries: {"target", "scale", "offset", "shift"} where shift is in seconds
    (positive = later). The file-wide shift lives in fcfg["time"]["shift_hours"].

    @param only  optional list of original column names to return (default: all mapped columns)
    @return dict {original column name: pd.Series with a sorted datetime index}
    """
    settings = fcfg["settings"]
    df = read(raw, settings)
    idx = parse_time(df, fcfg.get("time", {}))
    out = {}
    for orig, m in fcfg.get("mapping", {}).items():
        if orig not in df.columns:
            continue
        if only is not None:
            if orig not in only:
                continue
        elif not m.get("target"):
            continue
        vals = to_number(df[orig], settings.get("decimal", ".")).to_numpy()
        vals = vals * float(m.get("scale", 1.0) or 1.0) + float(m.get("offset", 0.0) or 0.0)
        shifted = idx + pd.to_timedelta(float(m.get("shift", 0) or 0), unit="s")
        ser = pd.Series(vals, index=shifted, name=orig)
        ser = ser[~ser.index.isna()].sort_index()
        out[orig] = ser.groupby(level=0).mean()
    return out


def to_series(raw, fcfg):
    """! Read one file with its config and return a DataFrame: datetime index, target column names.

    fcfg = {"settings": {...}, "time": {...}, "mapping": {orig: {"target", "scale", "offset", "shift"}}}
    Two columns of one file mapped to the same target are combined (first one wins where both have a value).
    """
    parts = {}
    for orig, ser in source_series(raw, fcfg).items():
        tgt = fcfg["mapping"][orig]["target"]
        parts[tgt] = ser if tgt not in parts else parts[tgt].combine_first(ser)
    if not parts:
        return pd.DataFrame(index=pd.DatetimeIndex([]))
    return pd.DataFrame(parts).sort_index()


def overlap(series):
    """! The period in which every given series has data: (start, end) or None."""
    spans = [(s.dropna().index.min(), s.dropna().index.max()) for s in series if s.notna().any()]
    if not spans:
        return None
    start, end = max(a for a, _ in spans), min(b for _, b in spans)
    return (start, end) if start <= end else None


def suggest_interval(frames):
    """! Median sampling interval (seconds) over all frames, rounded to a friendly value."""
    diffs = []
    for f in frames:
        if len(f) > 2:
            d = f.index.to_series().diff().dt.total_seconds().to_numpy()[1:]
            d = d[d > 0]
            if d.size:
                diffs.append(float(np.median(d)))
    if not diffs:
        return 60
    raw = min(diffs)  # the finest regular source decides; coarser ones are interpolated
    span = max(f.index.max() for f in frames if len(f)) - min(f.index.min() for f in frames if len(f))
    raw = max(raw, span.total_seconds() / 200000)  # keep the merged table at a sane size
    for nice in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400):
        if raw <= nice * 1.25:
            return nice
    return int(round(raw))


def merge(frames, mcfg=None):
    """! Merge per-file frames into one DataFrame on a regular time grid.

    mcfg = {"interval": seconds | None (auto), "start": str|None, "end": str|None,
            "gap_limit": max steps to fill, "targets": {name: {"agg", "fill", "transform"}},
            "order": [target names in display order]}

    Values of the same target from different files are combined (overlapping timestamps averaged).
    """
    mcfg = mcfg or {}
    frames = [f for f in frames if len(f) and len(f.columns)]
    if not frames:
        return pd.DataFrame()
    interval = int(mcfg.get("interval") or suggest_interval(frames))
    tcfg = mcfg.get("targets", {})
    combined = {}
    for f in frames:
        for c in f.columns:
            s = f[c].dropna()
            combined.setdefault(c, []).append(s)
    rule = f"{interval}s"
    cols = {}
    for name, parts in combined.items():
        s = pd.concat(parts).sort_index()
        s = s.groupby(level=0).mean()
        cfg = tcfg.get(name, {})
        transform = cfg.get("transform", "none")
        if transform == "diff":  # cumulative meter -> amount per original sample
            s = s.diff().clip(lower=0)
        elif transform == "rate":  # cumulative meter -> amount per second
            s = (s.diff() / (s.index.to_series().diff().dt.total_seconds())).clip(lower=0)
        agg = cfg.get("agg", "sum" if transform == "diff" else "mean")
        r = getattr(s.resample(rule), agg if agg in AGGS else "mean")()
        if agg == "sum":
            r = r.where(s.resample(rule).count() > 0)
        outlier = cfg.get("outliers")
        if outlier and outlier.get("method"):
            method = outlier["method"]
            threshold = float(outlier.get("threshold") or (1.5 if method == "outlier_iqr" else 3.0))
            r = r.mask(outlier_mask(r, method, threshold))
        cols[name] = r
    df = pd.DataFrame(cols)
    if df.empty:
        return df
    full = pd.date_range(df.index.min(), df.index.max(), freq=rule)
    df = df.reindex(full)
    gap = mcfg.get("gap_limit")
    gap = None if gap in (None, "", 0, "0") else int(gap)
    for name in df.columns:
        fill = tcfg.get(name, {}).get("fill", "interpolate")
        if fill == "interpolate":
            df[name] = df[name].interpolate(method="time", limit=gap, limit_area="inside")
        elif fill == "ffill":  # change-only logs (Home Assistant): a value holds until the next change
            df[name] = df[name].ffill()
    if mcfg.get("start"):
        df = df[df.index >= pd.Timestamp(mcfg["start"])]
    if mcfg.get("end"):
        df = df[df.index <= pd.Timestamp(mcfg["end"])]
    order = [c for c in mcfg.get("order", []) if c in df.columns]
    df = df[order + [c for c in df.columns if c not in order]]
    df.index.name = "time"
    df.attrs["interval"] = interval
    return df


def stats(df):
    """! Per column coverage and range, for the data overview table."""
    out = []
    n = len(df)
    for c in df.columns:
        s = df[c]
        valid = int(s.notna().sum())
        out.append({"name": c, "coverage": valid / n if n else 0, "valid": valid,
                    "min": None if valid == 0 else float(s.min()),
                    "max": None if valid == 0 else float(s.max()),
                    "mean": None if valid == 0 else float(s.mean())})
    return out


def trim_to_complete(df, columns):
    """! Rows from the first to the last timestamp where all given columns have a value."""
    ok = df[columns].notna().all(axis=1)
    if not ok.any():
        return df.iloc[0:0]
    first, last = ok.idxmax(), ok[::-1].idxmax()
    return df.loc[first:last]


def decimate(index, arrays, max_points=4000):
    """! Reduce series to at most ~max_points for plotting, keeping min and max of each bucket."""
    n = len(index)
    if n <= max_points:
        return list(index), [list(map(_f, a)) for a in arrays]
    buckets = max_points // 2
    edges = np.linspace(0, n, buckets + 1).astype(int)
    keep = set()
    for a in arrays:
        a = np.asarray(a, dtype=float)
        for lo, hi in zip(edges[:-1], edges[1:]):
            seg = a[lo:hi]
            if seg.size == 0:
                continue
            if np.all(np.isnan(seg)):
                keep.add(lo)
                continue
            keep.add(lo + int(np.nanargmin(seg)))
            keep.add(lo + int(np.nanargmax(seg)))
    idx = sorted(keep)
    return [index[i] for i in idx], [[_f(np.asarray(a, dtype=float)[i]) for i in idx] for a in arrays]


def _f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if (v != v or v in (float("inf"), float("-inf"))) else v


# ------------------------------------------------------------------ row filters (issues #11, #12)
def _compare(s, op, value):
    """! Boolean mask: which rows of series s satisfy `s op value`."""
    if op == "<":
        return s < value
    if op == "<=":
        return s <= value
    if op == ">":
        return s > value
    if op == ">=":
        return s >= value
    if op == "==":
        return s == value
    if op == "!=":
        return s != value
    if op == "between":
        lo, hi = value
        return (s >= lo) & (s <= hi)
    raise ValueError(f"Unknown filter operator '{op}'")


def outlier_mask(s, method="outlier_z", threshold=3.0):
    """! Boolean mask marking outliers in a numeric series.

    Methods:
    - ``outlier_z``    |x - mean| / std > threshold (classic z-score)
    - ``outlier_iqr``  outside [Q1 - threshold*IQR, Q3 + threshold*IQR] (Tukey fences)
    - ``outlier_mad``  |x - median| / (1.4826 * MAD) > threshold (robust to existing outliers)

    NaN values are never marked as outliers.
    """
    x = pd.to_numeric(s, errors="coerce")
    valid = x.notna()
    if valid.sum() < 4:
        return pd.Series(False, index=s.index)
    v = x[valid]
    if method == "outlier_z":
        std = v.std()
        if std == 0 or not np.isfinite(std):
            return pd.Series(False, index=s.index)
        score = (v - v.mean()).abs() / std
    elif method == "outlier_iqr":
        q1, q3 = v.quantile(0.25), v.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            return pd.Series(False, index=s.index)
        score = pd.Series(np.nan, index=v.index)
        below = v < (q1 - threshold * iqr)
        above = v > (q3 + threshold * iqr)
        result = pd.Series(False, index=s.index)
        result[v.index[below | above]] = True
        return result
    elif method == "outlier_mad":
        med = v.median()
        mad = (v - med).abs().median()
        if mad == 0:
            return pd.Series(False, index=s.index)
        score = (v - med).abs() / (1.4826 * mad)
    else:
        raise ValueError(f"Unknown outlier method '{method}'. Use one of: {', '.join(OUTLIER_METHODS)}")
    result = pd.Series(False, index=s.index)
    result[v.index[score > threshold]] = True
    return result


def apply_filters(df, filters):
    """! Apply a list of row filters to a DataFrame. Returns (filtered_df, info).

    Each filter is a dict: {"column": str, "op": str, "value": number|[lo,hi], "threshold": number}
    - Comparison ops ("<", "<=", ">", ">=", "==", "!=", "between") keep matching rows.
    - Outlier ops ("outlier_z", "outlier_iqr", "outlier_mad") REMOVE outlier rows.
    Rows where the column is NaN are kept for comparison ops (the model may not need that column)
    but are kept for outlier ops as well (NaN is not an outlier).
    All filters are combined with AND.

    @return (filtered DataFrame, {"kept": int, "removed": int, "per_filter": [...]})
    """
    if not filters:
        return df, {"kept": len(df), "removed": 0, "per_filter": []}
    mask = pd.Series(True, index=df.index)
    per_filter = []
    for f in filters:
        col = f.get("column")
        op = f.get("op", "<")
        if col not in df.columns:
            per_filter.append({"filter": f, "error": f"Column '{col}' not found"})
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        if op in OUTLIER_METHODS:
            threshold = float(f.get("threshold") or (1.5 if op == "outlier_iqr" else 3.0))
            outliers = outlier_mask(s, op, threshold)
            mask &= ~outliers
            per_filter.append({"filter": f, "removed": int(outliers.sum())})
        else:
            value = f.get("value")
            if op == "between":
                value = [float(value[0]), float(value[1])] if isinstance(value, (list, tuple)) else [float(f.get("lo", 0)), float(f.get("hi", 1))]
            else:
                value = float(value)
            # NaN rows: keep them (the filter column may not be a model input)
            m = _compare(s, op, value) | s.isna()
            mask &= m
            per_filter.append({"filter": f, "removed": int((~m).sum())})
    filtered = df[mask]
    return filtered, {"kept": len(filtered), "removed": int(len(df) - len(filtered)), "per_filter": per_filter}


def filter_summary(df, filters):
    """! How many rows each filter removes, without actually filtering. For the UI preview."""
    _, info = apply_filters(df, filters)
    return info


def filter_mask(df, filters):
    """! Boolean mask (True = keep) for a list of filters, without filtering the DataFrame.

    Use this with MultiFitter.run(row_mask=...) to fit on a subset of rows while the
    simulation still runs through all rows (preserving time continuity for states).
    """
    if not filters:
        return np.ones(len(df), dtype=bool)
    mask = pd.Series(True, index=df.index)
    for f in filters:
        col = f.get("column")
        op = f.get("op", "<")
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        if op in OUTLIER_METHODS:
            threshold = float(f.get("threshold") or (1.5 if op == "outlier_iqr" else 3.0))
            mask &= ~outlier_mask(s, op, threshold)
        else:
            value = f.get("value")
            if op == "between":
                value = [float(value[0]), float(value[1])] if isinstance(value, (list, tuple)) else [float(f.get("lo", 0)), float(f.get("hi", 1))]
            else:
                value = float(value)
            mask &= _compare(s, op, value) | s.isna()
    return mask.to_numpy(dtype=bool)
