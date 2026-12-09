import copy

import numpy as np
import pandas as pd
import pytest

from mufit import MultiFitter, Profile, ProfileGenerator
from mufit import profiles as pg

ROOM_MODEL = """
Qtr   = (Tenv - Tobj) * 0.001 / $U
Qsol  = Psol * 0.001 * $gsol
Qel   = Pe
dTobj = (Qtr + Qsol + Qel) * dt / $C
Tobj  = Tobj + dTobj
"""


def test_steps_match_profile_generator():
    spec = pg.from_profile(Profile)
    df = pg.generate(spec)
    legacy = ProfileGenerator(100, Profile)
    for name in Profile:
        assert np.allclose(df[name].to_numpy(), legacy[name].ffill().to_numpy()[:100])
    assert len(df) == 100 and isinstance(df.index, pd.DatetimeIndex)


@pytest.mark.parametrize("col, check", [
    ({"kind": "constant", "value": 3}, lambda v, h: np.all(v == 3)),
    ({"kind": "ramp", "start_value": 0, "end_value": 10}, lambda v, h: v[0] == 0 and v[-1] == 10),
    ({"kind": "daily", "mean": 5, "amplitude": 2, "peak_hour": 15}, lambda v, h: v[h == 15].max() == pytest.approx(7)),
    ({"kind": "sun", "peak": 400, "sunrise": 8, "sunset": 16}, lambda v, h: v[h < 8].max() == 0 and v[h == 12].max() == pytest.approx(400)),
    ({"kind": "schedule", "on": 1, "off": 0, "from_hour": 7, "to_hour": 22}, lambda v, h: v[h == 7].min() == 1 and v[h == 22].max() == 0),
    ({"kind": "random", "mean": 0, "step": 1, "min": -2, "max": 2}, lambda v, h: v.min() >= -2 and v.max() <= 2),
])
def test_kinds(col, check):
    df = pg.generate({"start": "2025-01-01", "interval": 3600, "length": 48, "columns": [{"name": "x", **col}]})
    assert check(df["x"].to_numpy(), df.index.hour.to_numpy())


def test_noise_is_reproducible():
    spec = {"interval": 60, "length": 50, "seed": 4, "columns": [{"name": "x", "kind": "constant", "value": 1, "noise": 0.5}]}
    a, b = pg.generate(spec), pg.generate(spec)
    assert a.equals(b) and a["x"].std() > 0.1


def test_bad_specs():
    with pytest.raises(ValueError):
        pg.generate({"columns": []})
    with pytest.raises(ValueError):
        pg.generate({"columns": [{"name": "a", "kind": "constant"}, {"name": "a", "kind": "constant"}]})
    with pytest.raises(ValueError):
        pg.generate({"columns": [{"name": "a", "kind": "sun", "sunrise": 18, "sunset": 6}]})
    spec = {"columns": [{"name": "Tenv", "kind": "constant"}], "simulate": {"model": ROOM_MODEL, "target": "Tobj"}}
    with pytest.raises(ValueError, match="Psol"):
        pg.generate(spec)


def test_simulated_data_fits_back_to_its_parameters():
    spec = copy.deepcopy(pg.ROOM_EXAMPLE)
    spec["simulate"]["model"] = ROOM_MODEL
    df = pg.generate(spec)
    mf = MultiFitter(model=ROOM_MODEL)
    mf.dt = spec["interval"]
    mf.loadData(df.reset_index(drop=True))
    mf.loadConstants({"U": 0.2, "C": 800, "gsol": 2})
    res = mf.fit("Tobj", method="least_squares", bounds={"U": [0.005, 1], "C": [100, 20000], "gsol": [0, 3]})
    assert res["params"]["U"] == pytest.approx(0.05, rel=0.03)
    assert res["params"]["C"] == pytest.approx(3000, rel=0.03)
    assert res["params"]["gsol"] == pytest.approx(1.0, rel=0.05)


def test_generate_endpoint_adds_and_updates_file(tmp_path, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from mufit.ui.server import SAMPLE_MODEL, create_app

    monkeypatch.setenv("FIMUFIT_HOME", str(tmp_path))
    c = TestClient(create_app())
    pid = c.post("/api/projects", json={"name": "g"}).json()["id"]
    c.patch(f"/api/projects/{pid}", json={"model": {"text": SAMPLE_MODEL}})
    spec = copy.deepcopy(pg.ROOM_EXAMPLE)
    assert c.post(f"/api/projects/{pid}/generate/preview", json={"spec": spec}).status_code == 200
    r = c.post(f"/api/projects/{pid}/generate", json={"spec": spec, "name": "room test"}).json()
    p = r["project"]
    assert p["files"][0]["name"] == "room test.csv"
    assert set(p["merged"]["columns"]) == {"Tenv", "Psol", "Pe", "Tobj"}
    assert p["merged"]["interval"] == 300
    # rename a column, regenerate with a longer period: the mapping is kept
    c.patch(f"/api/projects/{pid}/files/{r['fid']}", json={"mapping": {"Pe": {"target": "Pheat"}}})
    spec["length"] = 4032
    p = c.post(f"/api/projects/{pid}/generate", json={"spec": spec, "name": "room test", "fid": r["fid"]}).json()["project"]
    assert len(p["files"]) == 1 and p["files"][0]["rows"] == 4032
    assert p["files"][0]["mapping"]["Pe"]["target"] == "Pheat"
    assert p["files"][0]["generator"]["length"] == 4032
    bad = c.post(f"/api/projects/{pid}/generate/preview", json={"spec": {"columns": []}})
    assert bad.status_code == 400 and "column" in bad.json()["detail"]
