"""Tests for the row filter engine (issue #11) and outlier detection (issue #12),
plus the cases API (filtered subsets with their own models and parameter inheritance)."""
import io
import json
import zipfile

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

    def test_multi_case_example_is_ready_to_explore(self, client):
        r = client.post("/api/projects", json={
            "name": "Guided tour", "example": True, "multi_case": True,
        })
        assert r.status_code == 200, r.text
        p = r.json()
        assert len(p["cases"]) == 3
        night, day_open, day_closed = p["cases"]
        assert night["filters"] == [
            {"column": "Psol", "op": "==", "value": 0},
            {"column": "Blind", "op": "==", "value": 1},
        ]
        assert day_open["filters"] == [
            {"column": "Psol", "op": ">", "value": 50},
            {"column": "Blind", "op": "==", "value": 0},
        ]
        assert day_closed["filters"] == [
            {"column": "Psol", "op": ">", "value": 50},
            {"column": "Blind", "op": "==", "value": 1},
        ]
        assert day_open["uses"] == day_closed["uses"] == [night["id"]]
        assert "$U" in night["model"]["text"]
        for day in (day_open, day_closed):
            assert "&C1_U" in day["model"]["text"]
            assert "&C1_C" in day["model"]["text"]
            assert "$G" in day["model"]["text"]
        assert night["model"]["params"]["U"]["lo"] == 0.2
        assert night["model"]["params"]["U"]["hi"] == 1.5
        assert night["model"]["fixed"]["C"] == 12000
        assert "Blind" in p["merged"]["columns"]
        assert p["merged"]["rows"] == 480
        assert len(p["files"]) == 1
        assert p["files"][0]["name"] == "synthetic_sun_blinds.csv"
        chain = client.get(f"/api/projects/{p['id']}/cases/chain").json()
        assert chain["order"].index(night["id"]) < chain["order"].index(day_open["id"])
        assert chain["order"].index(night["id"]) < chain["order"].index(day_closed["id"])
        assert any(e.get("kind") == "parameter" and e.get("ref") == "&C1_U"
                   for e in chain["edges"])

    def test_case_filter_preserves_full_simulation_grid(self, client, project):
        from mufit.ui.server import case_fitter, load, merged_df
        pid = project["id"]
        case = client.post(f"/api/projects/{pid}/cases", json={
            "name": "Night", "filters": [{"column": "Psol", "op": "==", "value": 0}],
        }).json()
        mf = case_fitter(load(pid), case)
        original = merged_df(pid)
        complete = dp.trim_to_complete(original, ["Tenv", "Psol", "Pe"])
        assert len(mf.DF) == len(complete)
        assert 0 < int(mf.case_row_mask.sum()) < len(mf.DF)
        assert mf.case_filter_info["kept"] == int(mf.case_row_mask.sum())

    def test_multi_case_example_fits_night_u_and_day_g(self, client):
        p = client.post("/api/projects", json={
            "name": "Blind fitting tour", "example": True, "multi_case": True,
        }).json()
        for case, parameter, expected in zip(
                p["cases"], ("U", "G", "G"), (0.8, 0.65, 0.65)):
            response = client.post(f"/api/projects/{p['id']}/cases/{case['id']}/fit",
                                   json={"method": "least_squares", "maxiter": 60, "mode": "free"})
            assert response.status_code == 200, response.text
            job = response.json()
            for _ in range(200):
                status = client.get(f"/api/jobs/{job['id']}").json()
                if status["status"] != "running":
                    break
                import time
                time.sleep(0.05)
            assert status["status"] == "done", status.get("error")
            assert status["result"]["params"][parameter] == pytest.approx(expected, rel=0.12)

    def test_predict_data_scopes_for_individual_case(self, client):
        p = client.post("/api/projects", json={"example": True, "multi_case": True}).json()
        pid, case = p["id"], p["cases"][0]
        response = client.patch(f"/api/projects/{pid}", json={
            "filters": [{"column": "Blind", "op": "==", "value": 1}],
        })
        assert response.status_code == 200
        for scope, expected_rows in (("case", 290), ("project", 390), ("original", 480)):
            r = client.post(f"/api/projects/{pid}/simulate", json={
                "case": case["id"], "mode": "free", "part": "all", "data_scope": scope,
            })
            assert r.status_code == 200, r.text
            assert len(r.json()["chart"]["x"]) == expected_rows
            assert r.json()["data_scope"] == scope

    def test_combined_predict_merges_cases_and_reports_coverage(self, client):
        p = client.post("/api/projects", json={"example": True, "multi_case": True}).json()
        pid = p["id"]
        r = client.post(f"/api/projects/{pid}/simulate", json={
            "multi_case": True, "mode": "free", "part": "all", "data_scope": "original",
        })
        assert r.status_code == 200, r.text
        body = r.json()
        assert len(body["simulations"]) == 3
        assert body["coverage"]["rows"] == 480
        assert body["coverage"]["covered"] == 480
        assert sum(v is not None for v in body["chart"]["series"]["Tobj"]) == 480
        assert any(name.startswith("C1 ·") for name in body["chart"]["series"])
        strict = client.post(f"/api/projects/{pid}/simulate", json={
            "multi_case": True, "mode": "free", "part": "all", "data_scope": "original",
            "input_sources": {"Psol": {"source": "dataset", "part": "train"}},
        })
        assert strict.status_code == 200, strict.text
        assert strict.json()["strict_inputs"] is True
        assert strict.json()["coverage"]["covered"] < 480

        # An empty case filter must not silently assign those rows to another model.
        closed = p["cases"][2]
        client.patch(f"/api/projects/{pid}/cases/{closed['id']}", json={
            "filters": [{"column": "Psol", "op": ">", "value": 9999}],
        })
        r = client.post(f"/api/projects/{pid}/simulate", json={
            "multi_case": True, "mode": "free", "part": "all", "data_scope": "original",
        })
        assert r.status_code == 200, r.text
        assert r.json()["coverage"]["uncovered"] > 0
        assert sum(v is not None for v in r.json()["chart"]["series"]["Tobj"]) < 480

    def test_multi_case_example_requires_example_data(self, client):
        r = client.post("/api/projects", json={"name": "Invalid", "multi_case": True})
        assert r.status_code == 400
        assert client.get("/api/projects").json() == []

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
        assert len(body["chart"]["x"]) == body["filter_info"]["kept"]
        assert "metrics" in body and "chart" in body

    def test_project_filters_propagate_to_project_and_case_simulation(self, client, project):
        from mufit.ui.server import merged_df
        pid = project["id"]
        original = merged_df(pid)
        response = client.patch(f"/api/projects/{pid}", json={
            "filters": [{"column": "Psol", "op": "==", "value": 0}],
        })
        assert response.status_code == 200
        case = client.post(f"/api/projects/{pid}/cases", json={
            "name": "Night without heating",
            "filters": [{"column": "Pe", "op": "==", "value": 0}],
        }).json()
        simulated = client.post(f"/api/projects/{pid}/cases/{case['id']}/simulate", json={
            "mode": "free", "extra": ["Psol", "Pe"],
        })
        assert simulated.status_code == 200, simulated.json()
        body = simulated.json()
        assert all(v in (0, None) for v in body["chart"]["series"]["Psol"])
        assert all(v in (0, None) for v in body["chart"]["series"]["Pe"])
        assert body["filter_info"]["project"]["removed"] > 0
        assert body["filter_info"]["case"]["kept"] <= body["filter_info"]["project"]["kept"]
        assert body["filter_info"]["kept"] < len(original)

        project_sim = client.post(f"/api/projects/{pid}/simulate", json={
            "mode": "free", "extra": ["Psol"],
        })
        assert project_sim.status_code == 200, project_sim.json()
        assert all(v in (0, None) for v in project_sim.json()["chart"]["series"]["Psol"])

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

    def test_case_model_check_is_scoped_to_case(self, client, project):
        pid = project["id"]
        original = project["model"]["text"]
        case = client.post(f"/api/projects/{pid}/cases", json={"name": "Independent"}).json()
        text = "Tobj = Tobj + 1"
        r = client.post(f"/api/projects/{pid}/cases/{case['id']}/model/check", json={"text": text})
        assert r.status_code == 200
        assert client.get(f"/api/projects/{pid}/cases/{case['id']}").json()["model"]["text"] == text
        assert client.get(f"/api/projects/{pid}").json()["model"]["text"] == original

    def test_case_model_check_preserves_fit_flags(self, client, project):
        pid = project["id"]
        case = client.post(f"/api/projects/{pid}/cases", json={
            "name": "Fixed solar", "model": {"params": {
                "gsol": {"value": 1.0, "lo": 0.0, "hi": 3.0, "fit": False},
            }},
        }).json()
        r = client.post(f"/api/projects/{pid}/cases/{case['id']}/model/check",
                        json={"text": case["model"]["text"]})
        assert r.status_code == 200
        updated = client.get(f"/api/projects/{pid}/cases/{case['id']}").json()
        assert updated["model"]["params"]["gsol"]["fit"] is False

    def test_case_qualified_reference_resolves_and_chains(self, client, project):
        pid = project["id"]
        a = client.post(f"/api/projects/{pid}/cases", json={"name": "A"}).json()
        client.patch(f"/api/projects/{pid}/cases/{a['id']}", json={"model": {"params": {
            "U": {"value": 0.1, "lo": 0.005, "hi": 1.0, "fit": True},
        }}})
        b = client.post(f"/api/projects/{pid}/cases", json={
            "name": "B",
            "model": {"text": "Qtr = (Tenv - Tobj) * 0.001 / &C1_U\nTobj = Tobj + Qtr * dt / 1000",
                      "target": "Tobj"},
        }).json()
        chain = client.get(f"/api/projects/{pid}/cases/chain").json()
        assert any(e.get("kind") == "parameter" and e.get("ref") == "&C1_U" for e in chain["edges"])
        assert chain["order"].index(a["id"]) < chain["order"].index(b["id"])
        r = client.post(f"/api/projects/{pid}/cases/{b['id']}/simulate", json={"mode": "free"})
        assert r.status_code == 200, r.json()
        assert r.json()["case_refs"][0]["ref"] == "&C1_U"
        assert r.json()["case_refs"][0]["parameter"] == "U"

    def test_simulate_with_per_input_generated_profile(self, client, project):
        pid = project["id"]
        spec = {"start": project["merged"]["start"], "interval": project["merged"]["interval"],
                "length": project["merged"]["rows"],
                "columns": [{"name": "Psol", "kind": "constant", "value": 0, "noise": 0}],
                "simulate": {"enabled": False}}
        r = client.post(f"/api/projects/{pid}/simulate", json={
            "mode": "free", "extra": ["Psol"],
            "input_sources": {"Psol": {"source": "generate", "spec": spec}},
        })
        assert r.status_code == 200, r.json()
        values = r.json()["chart"]["series"]["Psol"]
        assert all(v in (0, None) for v in values)
        r = client.post(f"/api/projects/{pid}/simulate", json={
            "mode": "free", "input_sources": {"Psol": {"source": "dataset", "part": "test"}},
        })
        assert r.status_code == 200, r.json()

    def test_dataset_period_selection_does_not_fill_outside_period(self, client, project):
        from mufit.ui.server import load, prediction_frame, merged_df
        pid = project["id"]
        p = load(pid)
        frame = prediction_frame(p, {"input_sources": {"Psol": {"source": "dataset", "part": "train"}}})
        original = merged_df(pid)
        split = max(2, min(len(frame) - 2, int(round(len(frame) * float(p.get("split") or 0.7)))))
        assert frame.attrs["strict_inputs"] is True
        assert frame["Psol"].iloc[split:].isna().all()
        assert frame["Psol"].iloc[:split].equals(original["Psol"].iloc[:split])

    def test_prediction_periods_use_only_the_common_overlap(self, client, project):
        from mufit.ui.server import merged_df
        pid = project["id"]
        original = merged_df(pid)
        split = max(2, min(len(original) - 2, int(round(len(original) * float(project.get("split") or 0.7)))))
        trained = client.post(f"/api/projects/{pid}/simulate", json={
            "mode": "free", "part": "train",
            "input_sources": {"Psol": {"source": "dataset", "part": "train"}},
        })
        assert trained.status_code == 200, trained.json()
        body = trained.json()
        assert body["strict_inputs"] is True
        assert body["split_time"] is None
        assert pd.Timestamp(body["chart"]["x"][-1]) <= original.index[split - 1]
        assert len(body["chart"]["x"]) < len(original)

        incompatible = client.post(f"/api/projects/{pid}/simulate", json={
            "mode": "free", "part": "test",
            "input_sources": {"Psol": {"source": "dataset", "part": "train"}},
        })
        assert incompatible.status_code == 400
        assert "overlapping" in incompatible.json()["detail"].lower()

        disjoint = client.post(f"/api/projects/{pid}/simulate", json={
            "mode": "free", "part": "all",
            "input_sources": {
                "Psol": {"source": "dataset", "part": "train"},
                "Pe": {"source": "dataset", "part": "test"},
            },
        })
        assert disjoint.status_code == 400
        assert "overlapping" in disjoint.json()["detail"].lower()

    def test_generated_predict_profile_is_not_extrapolated(self, client, project):
        from mufit.ui.server import merged_df, prediction_frame
        pid = project["id"]
        p = client.get(f"/api/projects/{pid}").json()
        original = merged_df(pid)
        start = original.index[100]
        spec = {"start": start, "interval": original.attrs["interval"], "length": 8,
                "columns": [{"name": "Psol", "kind": "constant", "value": 0, "noise": 0}],
                "simulate": {"enabled": False}}
        frame = prediction_frame(p, {"part": "all", "input_sources": {
            "Psol": {"source": "generate", "spec": spec}},
        })
        assert frame["Psol"].iloc[:100].isna().all()
        assert frame["Psol"].iloc[108:].isna().all()
        assert frame["Psol"].iloc[100:108].notna().all()
        assert frame.attrs["strict_inputs"] is True
        assert frame.attrs["common_mask"].sum() == 8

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
        # An empty independent case dataset is rejected for simulation and fitting.
        r = client.post(f"/api/projects/{pid}/cases/{case['id']}/simulate", json={})
        assert r.status_code == 400
        assert "too little data" in r.json()["detail"].lower()
        r = client.post(f"/api/projects/{pid}/cases/{case['id']}/fit", json={"method": "least_squares"})
        assert r.status_code == 400
        assert "too little data" in r.json()["detail"].lower()

    def test_case_cycle_is_rejected(self, client, project):
        pid = project["id"]
        a = client.post(f"/api/projects/{pid}/cases", json={"name": "A"}).json()
        b = client.post(f"/api/projects/{pid}/cases", json={"name": "B", "uses": [a["id"]]}).json()
        r = client.patch(f"/api/projects/{pid}/cases/{a['id']}", json={"uses": [b["id"]]})
        assert r.status_code == 400
        assert "cycle" in r.json()["detail"].lower()
        assert client.get(f"/api/projects/{pid}/cases/{a['id']}").json()["uses"] == []

    def test_export_import_preserves_cases(self, client, project):
        pid = project["id"]
        a = client.post(f"/api/projects/{pid}/cases", json={"name": "A"}).json()
        client.post(f"/api/projects/{pid}/cases", json={"name": "B", "uses": [a["id"]]})
        exported = client.get(f"/api/projects/{pid}/export")
        assert exported.status_code == 200
        with zipfile.ZipFile(io.BytesIO(exported.content)) as z:
            assert "cases/case_1.json" in z.namelist()
            assert "cases/case_2.txt" in z.namelist()
            script = z.read("run_with_python.py").decode()
            assert "def ordered_cases" in script
            assert "case_refs" in script
            assert "reset_every=reset_every" in script
            assert "apply_filters(data, project.get(\"filters\")" in script
        imported = client.post("/api/import", files={
            "file": ("demo.fimufit.zip", exported.content, "application/zip"),
        })
        assert imported.status_code == 200, imported.json()
        body = imported.json()
        assert len(body["cases"]) == 2
        assert body["cases"][1]["uses"] == [a["id"]]

    def test_deleting_case_remaps_later_references(self, client, project):
        pid = project["id"]
        a = client.post(f"/api/projects/{pid}/cases", json={"name": "A"}).json()
        client.post(f"/api/projects/{pid}/cases", json={"name": "B"})
        c = client.post(f"/api/projects/{pid}/cases", json={
            "name": "C", "model": {"text": "y = x + &C2_U"},
        }).json()
        d = client.post(f"/api/projects/{pid}/cases", json={
            "name": "D", "model": {"text": "y = x + &C1_U"},
        }).json()
        # D directly references A, so A cannot be deleted yet.
        assert client.delete(f"/api/projects/{pid}/cases/{a['id']}").status_code == 400
        assert client.delete(f"/api/projects/{pid}/cases/{d['id']}").status_code == 200
        # With D gone, deleting A remaps C's reference from case 2 to case 1.
        assert client.delete(f"/api/projects/{pid}/cases/{a['id']}").status_code == 200
        assert "&C1_U" in client.get(f"/api/projects/{pid}/cases/{c['id']}").json()["model"]["text"]

    def test_editing_dependency_marks_dependents_stale(self, client, project):
        from mufit.ui.server import load, save
        pid = project["id"]
        a = client.post(f"/api/projects/{pid}/cases", json={"name": "A"}).json()
        b = client.post(f"/api/projects/{pid}/cases", json={"name": "B", "uses": [a["id"]]}).json()
        p = load(pid)
        for case in p["cases"]:
            case["fit"] = {"params": {"U": 0.1}, "finished": 1}
        save(p)
        changed = p["cases"][0]["model"]["text"] + "\n# definition changed"
        r = client.post(f"/api/projects/{pid}/cases/{a['id']}/model/check", json={"text": changed})
        assert r.status_code == 200
        assert client.get(f"/api/projects/{pid}/cases/{a['id']}").json()["fit"]["stale"] is True
        assert client.get(f"/api/projects/{pid}/cases/{b['id']}").json()["fit"]["stale"] is True

    def test_unknown_case_404(self, client, project):
        pid = project["id"]
        assert client.get(f"/api/projects/{pid}/cases/abcdef123").status_code == 404

    def test_info_includes_filter_ops(self, client):
        info = client.get("/api/info").json()
        assert "filter_ops" in info and "outlier_methods" in info
        assert "outlier_z" in info["outlier_methods"]
        assert "between" in info["filter_ops"]
