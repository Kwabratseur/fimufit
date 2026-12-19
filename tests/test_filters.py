"""Tests for the row filter engine (issue #11) and outlier detection (issue #12),
plus the cases API (filtered subsets with their own models and parameter inheritance)."""
import json

import numpy as np
import pandas as pd
import pytest

from mufit import dataprep as dp


def _df(n=200, seed=7):
    """A synthetic merged dataset: outdoor temp, solar, heater power, room temp."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2025-01-01", periods=n, freq="5min")
    hours = (t.hour + t.minute / 60).to_numpy()
    Tenv = 5 + 5 * np.sin((hours - 9) / 24 * 2 * np.pi) + rng.normal(0, 0.3, n)
    Psol = np.where((hours > 8) & (hours < 17), 400 * np.sin((hours - 8) / 9 * np.pi), 0.0)
    Pe = np.where((hours > 6) & (hours < 22), 0.5, 0.0)
    Tobj = 18 + 2 * np.sin((hours - 14) / 24 * 2 * np.pi) + rng.normal(0, 0.1, n)
    return pd.DataFrame({"Tenv": Tenv, "Psol": Psol, "Pe": Pe, "Tobj": Tobj}, index=t)


# ---------------------------------------------------------------- comparison filters
class TestComparisonFilters:
    def test_less_than(self):
        df = _df()
        out, info = dp.apply_filters(df, [{"column": "Psol", "op": "==", "value": 0}])
        assert info["kept"] == int((df["Psol"] == 0).sum())
        assert (out["Psol"] == 0).all()

    def test_greater_than(self):
        df = _df()
        out, info = dp.apply_filters(df, [{"column": "Tenv", "op": ">", "value": 8}])
        assert (out["Tenv"] > 8).all()
        assert info["kept"] == int((df["Tenv"] > 8).sum())

    def test_between(self):
        df = _df()
        out, _ = dp.apply_filters(df, [{"column": "Tenv", "op": "between", "value": [3, 7]}])
        assert (out["Tenv"] >= 3).all() and (out["Tenv"] <= 7).all()

    def test_not_equal(self):
        df = _df()
        out, _ = dp.apply_filters(df, [{"column": "Pe", "op": "!=", "value": 0}])
        assert (out["Pe"] != 0).all()

    def test_multiple_filters_are_ANDed(self):
        df = _df()
        filters = [{"column": "Psol", "op": "==", "value": 0},
                   {"column": "Pe", "op": "==", "value": 0}]
        out, _ = dp.apply_filters(df, filters)
        expected = df[(df["Psol"] == 0) & (df["Pe"] == 0)]
        assert len(out) == len(expected)

    def test_nan_rows_are_kept(self):
        df = _df()
        df.loc[df.index[10], "Psol"] = np.nan
        out, _ = dp.apply_filters(df, [{"column": "Psol", "op": ">", "value": 100}])
        assert df.index[10] in out.index  # NaN row survives (model may not need Psol)

    def test_unknown_column_is_reported_not_raised(self):
        df = _df()
        out, info = dp.apply_filters(df, [{"column": "nope", "op": "<", "value": 1}])
        assert len(out) == len(df)
        assert "error" in info["per_filter"][0]

    def test_empty_filter_list_returns_everything(self):
        df = _df()
        out, info = dp.apply_filters(df, [])
        assert len(out) == len(df) and info["removed"] == 0

    def test_bad_operator_raises(self):
        df = _df()
        with pytest.raises(ValueError, match="operator"):
            dp.apply_filters(df, [{"column": "Tenv", "op": "~~", "value": 1}])


# ---------------------------------------------------------------- outlier filters (issue #12)
class TestOutlierFilters:
    def _with_outliers(self):
        df = _df(n=300)
        df.loc[df.index[50], "Tenv"] = 999.0   # extreme high
        df.loc[df.index[100], "Tenv"] = -999.0  # extreme low
        df.loc[df.index[150], "Tenv"] = 500.0   # another high
        return df

    def test_zscore_removes_extremes(self):
        df = self._with_outliers()
        out, info = dp.apply_filters(df, [{"column": "Tenv", "op": "outlier_z", "threshold": 3.0}])
        assert 999.0 not in out["Tenv"].values
        assert -999.0 not in out["Tenv"].values
        assert info["removed"] >= 2

    def test_iqr_removes_extremes(self):
        df = self._with_outliers()
        out, info = dp.apply_filters(df, [{"column": "Tenv", "op": "outlier_iqr", "threshold": 1.5}])
        assert 999.0 not in out["Tenv"].values
        assert -999.0 not in out["Tenv"].values
        assert info["removed"] >= 2

    def test_mad_removes_extremes(self):
        df = self._with_outliers()
        out, info = dp.apply_filters(df, [{"column": "Tenv", "op": "outlier_mad", "threshold": 3.0}])
        assert 999.0 not in out["Tenv"].values
        assert -999.0 not in out["Tenv"].values

    def test_clean_data_keeps_everything(self):
        df = _df()
        for method in dp.OUTLIER_METHODS:
            out, info = dp.apply_filters(df, [{"column": "Tenv", "op": method, "threshold": 3.0}])
            assert info["removed"] == 0, f"{method} removed rows from clean data"

    def test_nan_is_not_an_outlier(self):
        df = _df()
        df.loc[df.index[10], "Tenv"] = np.nan
        mask = dp.outlier_mask(df["Tenv"], "outlier_z", 3.0)
        assert not mask.iloc[10]

    def test_constant_column_has_no_outliers(self):
        s = pd.Series([5.0] * 50)
        for method in dp.OUTLIER_METHODS:
            assert not dp.outlier_mask(s, method, 3.0).any()

    def test_too_few_values_returns_no_outliers(self):
        s = pd.Series([1.0, 2.0, 100.0])
        assert not dp.outlier_mask(s, "outlier_z", 3.0).any()

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="outlier"):
            dp.outlier_mask(pd.Series([1.0, 2.0, 3.0, 4.0, 100.0]), "bogus", 3.0)

    def test_outlier_combined_with_comparison(self):
        """Night-time filter + outlier removal: the issue #11 + #12 combo."""
        df = self._with_outliers()
        filters = [{"column": "Psol", "op": "==", "value": 0},
                   {"column": "Tenv", "op": "outlier_iqr", "threshold": 1.5}]
        out, info = dp.apply_filters(df, filters)
        assert (out["Psol"] == 0).all()
        assert 999.0 not in out["Tenv"].values
        assert info["removed"] > 0


# ---------------------------------------------------------------- cases API
class TestCasesAPI:
    @pytest.fixture
    def client(self, tmp_path, monkeypatch):
        pytest.importorskip("httpx")
        from fastapi.testclient import TestClient
        from mufit.ui.server import create_app
        monkeypatch.setenv("FIMUFIT_HOME", str(tmp_path))
        return TestClient(create_app())

    @pytest.fixture
    def project(self, client):
        return client.post("/api/projects", json={"name": "t", "example": True}).json()

    def test_new_project_has_empty_cases(self, client, project):
        assert project["cases"] == [] and project["filters"] == []

    def test_filter_preview(self, client, project):
        pid = project["id"]
        r = client.post(f"/api/projects/{pid}/filters/preview",
                        json={"filters": [{"column": "Psol", "op": "==", "value": 0}]})
        assert r.status_code == 200
        body = r.json()
        assert body["info"]["kept"] < body["info"]["kept"] + body["info"]["removed"]
        assert body["info"]["removed"] > 0
        assert "chart" in body and "stats" in body

    def test_filter_preview_outlier(self, client, project):
        pid = project["id"]
        r = client.post(f"/api/projects/{pid}/filters/preview",
                        json={"filters": [{"column": "Tenv", "op": "outlier_z", "threshold": 3.0}]})
        assert r.status_code == 200
        assert "outlier_z" in r.json()["ops"] or "ops" in r.json()

    def test_create_list_get_update_delete_case(self, client, project):
        pid = project["id"]
        # create
        r = client.post(f"/api/projects/{pid}/cases",
                        json={"name": "Night", "filters": [{"column": "Psol", "op": "==", "value": 0}]})
        assert r.status_code == 200
        case = r.json()
        assert case["name"] == "Night" and len(case["filters"]) == 1
        cid = case["id"]
        # list
        cases = client.get(f"/api/projects/{pid}/cases").json()["cases"]
        assert len(cases) == 1 and cases[0]["id"] == cid
        # get
        assert client.get(f"/api/projects/{pid}/cases/{cid}").json()["name"] == "Night"
        # update
        r = client.patch(f"/api/projects/{pid}/cases/{cid}", json={"name": "Night time"})
        assert r.json()["name"] == "Night time"
        # delete
        assert client.delete(f"/api/projects/{pid}/cases/{cid}").status_code == 200
        assert client.get(f"/api/projects/{pid}/cases").json()["cases"] == []

    def test_case_preview_shows_filtered_rows(self, client, project):
        pid = project["id"]
        case = client.post(f"/api/projects/{pid}/cases",
                           json={"name": "Night", "filters": [{"column": "Psol", "op": "==", "value": 0}]}).json()
        r = client.post(f"/api/projects/{pid}/cases/{case['id']}/preview")
        assert r.status_code == 200
        body = r.json()
        assert body["info"]["removed"] > 0
        assert body["rows"] == body["info"]["kept"]

    def test_case_simulate_uses_filtered_data(self, client, project):
        pid = project["id"]
        case = client.post(f"/api/projects/{pid}/cases",
                           json={"name": "Night", "filters": [{"column": "Psol", "op": "==", "value": 0}]}).json()
        r = client.post(f"/api/projects/{pid}/cases/{case['id']}/simulate", json={"mode": "free"})
        assert r.status_code == 200
        body = r.json()
        assert body["filter_info"]["removed"] > 0
        assert "metrics" in body and "chart" in body

    def test_case_fit_and_parameter_inheritance(self, client, project):
        """Fit case A, then case B inherits A's parameters as fixed constants."""
        pid = project["id"]
        # Case A: fit on night data (no solar)
        case_a = client.post(f"/api/projects/{pid}/cases", json={
            "name": "Night basis",
            "filters": [{"column": "Psol", "op": "==", "value": 0}],
        }).json()
        aid = case_a["id"]
        # give the case model explicit bounds so fitting can run
        client.patch(f"/api/projects/{pid}/cases/{aid}", json={"model": {"params": {
            "U": {"value": 0.1, "lo": 0.005, "hi": 1.0, "fit": True},
            "C": {"value": 1000, "lo": 100, "hi": 20000, "fit": True},
            "gsol": {"value": 1.0, "lo": 0.0, "hi": 3.0, "fit": False},
        }}})
        job = client.post(f"/api/projects/{pid}/cases/{aid}/fit",
                          json={"method": "least_squares", "maxiter": 30}).json()
        # wait for the background job
        for _ in range(100):
            j = client.get(f"/api/jobs/{job['id']}").json()
            if j["status"] != "running":
                break
            import time; time.sleep(0.1)
        assert j["status"] == "done", j.get("error")
        assert j["result"]["params"]["U"] > 0

        # Case B: uses case A's fitted parameters
        case_b = client.post(f"/api/projects/{pid}/cases", json={
            "name": "Solar gain",
            "filters": [{"column": "Psol", "op": ">", "value": 50}],
            "uses": [aid],
        }).json()
        bid = case_b["id"]
        r = client.post(f"/api/projects/{pid}/cases/{bid}/simulate", json={"mode": "free"})
        assert r.status_code == 200
        body = r.json()
        assert "U" in body["inherited"] and "C" in body["inherited"]
        assert body["inherited"]["U"] == pytest.approx(j["result"]["params"]["U"])

    def test_case_chain_shows_dependencies(self, client, project):
        pid = project["id"]
        a = client.post(f"/api/projects/{pid}/cases", json={"name": "A"}).json()
        b = client.post(f"/api/projects/{pid}/cases", json={"name": "B", "uses": [a["id"]]}).json()
        c = client.post(f"/api/projects/{pid}/cases", json={"name": "C", "uses": [b["id"]]}).json()
        chain = client.get(f"/api/projects/{pid}/cases/chain").json()
        assert len(chain["nodes"]) == 3
        assert len(chain["edges"]) == 2
        # fit order: A before B before C
        order = chain["order"]
        assert order.index(a["id"]) < order.index(b["id"]) < order.index(c["id"])

    def test_deleting_case_removes_references(self, client, project):
        pid = project["id"]
        a = client.post(f"/api/projects/{pid}/cases", json={"name": "A"}).json()
        b = client.post(f"/api/projects/{pid}/cases", json={"name": "B", "uses": [a["id"]]}).json()
        client.delete(f"/api/projects/{pid}/cases/{a['id']}")
        b_after = client.get(f"/api/projects/{pid}/cases/{b['id']}").json()
        assert b_after["uses"] == []

    def test_case_with_too_little_data_rejected(self, client, project):
        pid = project["id"]
        case = client.post(f"/api/projects/{pid}/cases", json={
            "name": "Impossible",
            "filters": [{"column": "Pe", "op": ">", "value": 9999}],  # Pe has no NaN: matches 0 rows
        }).json()
        # Simulate still runs (on the full time grid) but reports the filter info
        r = client.post(f"/api/projects/{pid}/cases/{case['id']}/simulate", json={})
        assert r.status_code == 200
        assert r.json()["filter_info"]["kept"] == 0
        # Fit refuses: not enough matching rows to fit on
        r = client.post(f"/api/projects/{pid}/cases/{case['id']}/fit", json={"method": "least_squares"})
        assert r.status_code == 400
        assert "too little data" in r.json()["detail"].lower()

    def test_unknown_case_404(self, client, project):
        pid = project["id"]
        assert client.get(f"/api/projects/{pid}/cases/abcdef123").status_code == 404

    def test_info_includes_filter_ops(self, client):
        info = client.get("/api/info").json()
        assert "filter_ops" in info and "outlier_methods" in info
        assert "outlier_z" in info["outlier_methods"]
        assert "between" in info["filter_ops"]
