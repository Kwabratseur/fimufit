from pathlib import Path

import pandas as pd
import pytest

from mufit import dataprep as dp

SAMPLES = Path(__file__).parent.parent / "mufit" / "sample_data"


def _cfg(name, **mapping):
    raw = (SAMPLES / name).read_bytes()
    info = dp.inspect(raw, name)
    m = {c["name"]: {"target": None, "scale": 1.0, "offset": 0.0} for c in info["columns"]}
    for col, extra in mapping.items():
        m[col.replace("__", " ")].update(extra)
    return raw, {"settings": info["settings"], "time": info["time"], "mapping": m}


def test_sniff_logger_with_decimal_comma_and_day_first():
    raw, cfg = _cfg("logger_woonkamer.csv")
    assert cfg["settings"]["delimiter"] == ";"
    assert cfg["settings"]["decimal"] == ","
    assert cfg["time"]["dayfirst"] is True
    df = dp.to_series(raw, {**cfg, "mapping": {"Binnentemperatuur (°C)": {"target": "Tobj"}}})
    assert df.index[0] == pd.Timestamp("2025-01-06 00:00")
    assert 14 < df["Tobj"].mean() < 23


def test_column_time_shift_and_offset():
    raw, cfg = _cfg("logger_woonkamer.csv")
    cfg["mapping"]["Binnentemperatuur (°C)"] = {"target": "Tobj"}
    base = dp.to_series(raw, cfg)["Tobj"]
    cfg["mapping"]["Binnentemperatuur (°C)"] = {"target": "Tobj", "shift": -3 * 86400, "offset": 2.0}
    moved = dp.to_series(raw, cfg)["Tobj"]
    assert moved.index[0] == base.index[0] - pd.Timedelta(days=3)
    assert moved.iloc[10] == pytest.approx(base.iloc[10] + 2.0)


def test_shift_only_affects_its_own_column():
    raw, cfg = _cfg("logger_woonkamer.csv")
    cfg["mapping"]["Binnentemperatuur (°C)"] = {"target": "Tobj", "shift": 3600}
    cfg["mapping"]["RV (%)"] = {"target": "RH"}
    s = dp.source_series(raw, cfg)
    assert s["Binnentemperatuur (°C)"].index[0] - s["RV (%)"].index[0] == pd.Timedelta(hours=1)


def test_overlap_after_shifting_years_apart():
    raw_w, cfg_w = _cfg("knmi_weather_hourly.txt", T={"target": "Tenv", "scale": 0.1})
    raw_l, cfg_l = _cfg("logger_woonkamer.csv")
    cfg_l["mapping"]["Binnentemperatuur (°C)"] = {"target": "Tobj"}
    cfg_w["time"]["shift_hours"] = -2 * 365 * 24
    w, l = dp.to_series(raw_w, cfg_w)["Tenv"], dp.to_series(raw_l, cfg_l)["Tobj"]
    assert dp.overlap([w, l]) is None
    cfg_w["mapping"]["T"]["shift"] = 2 * 365 * 86400  # move the column back by the same amount
    w = dp.to_series(raw_w, cfg_w)["Tenv"]
    start, end = dp.overlap([w, l])
    assert end - start > pd.Timedelta(days=6)


def test_merge_custom_interval():
    raw, cfg = _cfg("logger_woonkamer.csv")
    cfg["mapping"]["Binnentemperatuur (°C)"] = {"target": "Tobj"}
    df = dp.merge([dp.to_series(raw, cfg)], {"interval": 120})
    assert df.attrs["interval"] == 120
    assert (df.index[1] - df.index[0]) == pd.Timedelta(seconds=120)


def test_merge_applies_raw_column_outlier_setting():
    frame = pd.DataFrame({"x": [10.0, 10.0, 10.0, 10.0, 100.0, 10.0, 10.0, 10.0]},
                         index=pd.date_range("2025-01-01", periods=8, freq="min"))
    df = dp.merge([frame], {"interval": 60, "targets": {"x": {
        "fill": "none", "outliers": {"method": "outlier_z", "threshold": 1.5},
    }}})
    assert df["x"].isna().sum() == 1
    assert df["x"].max() == 10


def test_sources_endpoint(tmp_path, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from mufit.ui.server import create_app

    monkeypatch.setenv("FIMUFIT_HOME", str(tmp_path))
    c = TestClient(create_app())
    p = c.post("/api/projects", json={"name": "t", "example": True}).json()
    r = c.get(f"/api/projects/{p['id']}/sources").json()
    assert {l["target"] for l in r["lanes"]} == {"Tobj", "Tenv", "Psol", "Pe"}
    assert r["overlap"] is not None
    lane = next(l for l in r["lanes"] if l["target"] == "Tenv")
    c.patch(f"/api/projects/{p['id']}/files/{lane['fid']}", json={"mapping": {lane["col"]: {"shift": 86400}}})
    moved = next(l for l in c.get(f"/api/projects/{p['id']}/sources").json()["lanes"] if l["target"] == "Tenv")
    assert pd.Timestamp(moved["start"]) - pd.Timestamp(lane["start"]) == pd.Timedelta(days=1)
    assert moved["shift"] == 86400


def test_mapping_rejects_bad_numbers(tmp_path, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from mufit.ui.server import create_app

    monkeypatch.setenv("FIMUFIT_HOME", str(tmp_path))
    c = TestClient(create_app())
    p = c.post("/api/projects", json={"name": "t", "example": True}).json()
    f = p["files"][0]
    col = next(iter(f["mapping"]))
    assert c.patch(f"/api/projects/{p['id']}/files/{f['id']}", json={"mapping": {col: {"shift": "soon"}}}).status_code == 400
    assert c.patch(f"/api/projects/{p['id']}/files/{f['id']}", json={"mapping": {col: {"shift": None}}}).status_code == 400
