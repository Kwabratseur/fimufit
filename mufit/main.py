#!/usr/bin/env python3
"""! @brief Defines the MultiFitter classes.

  @file main.py

  @section description_MultiFitter Description
  Defines the base and end user class for all fitting purposes, model and data agnostic
  - multifitter

  The model is a set of lambda functions (lambdaDict) with their inputs (lambdaMap), or a
  text model (see mufit.model) which is compiled into the same two dictionaries.

  Two simulation paths exist:
  - the original step-by-step API (Simulate, Evolver, BulkEvolver, ...) which keeps its
    behaviour and error-array format for existing scripts
  - a fast path (run, fit, sweep) used by BulkError, scipyOptimize and the web UI. It does
    not touch pandas inside the time loop and does not grow internal state between runs.

  @section notes_MultiFitter Notes
  - Comments are Doxygen compatible.

  @section author_sensors Author(s)
  - Created by Jeroen van 't Ende 27/11/2022

  Copyright (c) 2025 Jeroen van 't Ende.  All rights reserved.
"""
import itertools
import json
import math
import os
import random
import time
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, least_squares, minimize

from .model import compile_model

## Example profile dictionary as input for the generator
Profile = {"Tenv": [10, 20, 18, 40, 25, 60, 18, 80, 8, 100],
           "Pe": [700, 10, 200, 20, 0, 60, 700, 100],  # 700W up to point 10, then 200W up to 20, 0W up to 60, 700W up to 100
           "Tobj": [24, 100],
           "Psol": [0, 10, 100, 20, 200, 30, 300, 40, 250, 50, 225, 60, 200, 70, 175, 80, 125, 90, 0, 100]}

METHODS = {
    "differential_evolution": "Global search inside the bounds. Slow but robust, best first choice.",
    "Nelder-Mead": "Local simplex search. Fast, needs a decent starting guess.",
    "Powell": "Local search, one direction at a time. Good for few parameters.",
    "L-BFGS-B": "Local gradient search inside the bounds. Fast on smooth models.",
    "least_squares": "Trust-region least squares on the residuals. Fast and precise near the answer.",
    "evolver": "The original mufit BulkEvolver: random walk per parameter.",
    "grid": "Try every combination on a grid between the bounds (parameterSearchMap).",
}

METRICS = ("sae", "mae", "rmse", "sse")


def ProfileGenerator(length, Profile):
    """! Profile generator function, returns a dataframe with the profile.

    @param  length  the length of the dataset to be generated
    @param Profile  A dictionary with name:array pairs where the array has format [value,upto,value,upto,etc....]

    @return A Pandas dataFrame of length with the specified profile
    """
    df = pd.DataFrame(index=range(length), dtype=float)
    for x in Profile:
        df[x] = np.nan
        for j, y in enumerate(Profile[x]):
            if j == 0:
                df.loc[0:Profile[x][j + 1], x] = y
            if j % 2 == 0:
                df.loc[Profile[x][j - 1]:Profile[x][j + 1], x] = y
    return df


## An Example generated profile
SimThis = ProfileGenerator(100, Profile)


def score(residuals, metric="sae"):
    """! Reduce an array of residuals to one number. NaN residuals are ignored."""
    r = np.asarray(residuals, dtype=float)
    r = r[~np.isnan(r)]
    if r.size == 0:
        return float("inf")
    if metric == "mae":
        return float(np.mean(np.abs(r)))
    if metric == "rmse":
        return float(np.sqrt(np.mean(r ** 2)))
    if metric == "sse":
        return float(np.sum(r ** 2))
    return float(np.sum(np.abs(r)))  # "sae": sum of absolute errors, the original mufit error


def metrics(measured, predicted):
    """! Common goodness-of-fit numbers for two equally long arrays."""
    m = np.asarray(measured, dtype=float)
    p = np.asarray(predicted, dtype=float)
    ok = ~(np.isnan(m) | np.isnan(p))
    if ok.sum() == 0:
        return {"n": 0, "mae": None, "rmse": None, "bias": None, "r2": None, "max_abs": None}
    m, p = m[ok], p[ok]
    r = m - p
    ss_tot = float(np.sum((m - m.mean()) ** 2))
    return {"n": int(ok.sum()),
            "mae": float(np.mean(np.abs(r))),
            "rmse": float(np.sqrt(np.mean(r ** 2))),
            "bias": float(np.mean(p - m)),
            "r2": (1.0 - float(np.sum(r ** 2)) / ss_tot) if ss_tot > 0 else None,
            "max_abs": float(np.max(np.abs(r)))}


class _StopRun(Exception):
    """Internal: the model hit a numeric error; the run is marked as failed."""


class FitCancelled(Exception):
    """Raised inside an optimizer callback when the user cancels a fit."""


class MultiFitter(object):
    """! The MultiFitter base class.

    Defines the base class which enables parameter fitting, loading data, visualization, simulation
    """

    def __init__(self, Instance=None, lambdaMap=None, lambdaDict=None, verbose=0, model=None):
        """! The multifitter base class initializer.

        @param Instance  optional name; when given, best constants are stored in <Instance>.json
                         and loaded again next time (previous behaviour). None = no files written.
        @param lambdaMap  lambdaMap dictionary with array of variables, constants have a prefix of $ when they have to be fitted, * if they are truly constant
        @param lambdaDict  lambdaDict dictionary with lambdafunctions
        @param verbose  verbose level, generates more output for debugging
        @param model  model text (see mufit.model); replaces lambdaMap/lambdaDict when given
        """
        self.Verbose = verbose
        self.model_text = model
        self.model_info = None
        if model is not None:
            lambdaMap, lambdaDict, self.model_info = compile_model(model)
        if lambdaMap is not None:
            self.lambdaMap = lambdaMap
        else:
            if self.Verbose >= 1:
                print("lambdaMap not initialized, using testcase")
            self.lambdaMap = {"Qtr": ["Tobj", "Tenv", "$U"],
                              "Qsol": ["Psol"],
                              "Qel": ["Pe"],
                              "dTobj": ["Qtr", "Qsol", "Qel", "dt", "$C"],
                              "Tobj": ["Tobj", "dTobj"]}
        if lambdaDict is not None:
            self.lambdaDict = lambdaDict
        else:
            if self.Verbose >= 1:
                print("lambdaDict not initialized, using testcase")
            self.lambdaDict = {"Qtr": lambda Tobj, Tenv, U: (Tenv - Tobj) * 0.001 / U,
                               "Qsol": lambda Psol: Psol * 0.001,
                               "Qel": lambda Pe: Pe * 0.001,
                               "dTobj": lambda Qtr, Qsol, Qel, dt, C: (Qtr + Qsol + Qel) * dt / C,
                               "Tobj": lambda Tobj, dTobj: Tobj + dTobj}
        ## The variables change every step
        self.variables = {"dt": 1.0}
        ## The constants stay constant unless fitted
        self.constants = {}
        ## The solvelist so that not all constants have to be fitted
        self.solveList = {}
        ## The predictors calculated by applying lambdafunctions
        self.predictors = {}
        ## The error array contains [index, error, y, y-predicted, constants...]
        self.index = 0
        self.error = []
        self.dt = 1
        self._sdf_rows = []
        self._rows = None
        self.dataLength = 0
        for i in self.lambdaMap:
            for j in self.lambdaMap[i]:
                if j.startswith("*"):
                    self.constants[j[1:]] = 1.0
                elif j.startswith("$"):
                    self.constants[j[1:]] = 1.0
                    self.solveList[j[1:]] = 1.0
                else:
                    if j not in self.lambdaMap:
                        self.variables[j] = 1.0
            self.predictors[i] = 1.0
        self.initialPredictors = dict(self.predictors)
        self._argspec = {k: [a.lstrip("$*") for a in v] for k, v in self.lambdaMap.items()}

        self.columns = ["index", "error", "y", "y-predicted"] + list(self.constants)

        self.Instance = "{}.json".format(Instance) if Instance else None
        if self.Instance:
            if os.path.exists(self.Instance):
                if self.Verbose >= 1:
                    print("Stored data found..")
                self.LoadedInstance = self.storeJson()
                self.loadConstants(self.LoadedInstance)
            else:
                if self.Verbose >= 1:
                    print("No data stored yet.. Creating file")
                self.storeJson(data=self.constants)

        if self.Verbose >= 1:
            print(self.solveList)
            print(self.constants)
            print(self.variables)
            print(self.predictors)

    # ------------------------------------------------------------------ persistence
    def storeJson(self, data=None):
        """! Store constants in <Instance>.json (and append a line to Backup_constants.jsonl),
        or read them back when data is None. Does nothing without an Instance name."""
        if not self.Instance:
            return {} if data is None else None
        if data is not None:
            with open(self.Instance, "w") as f:
                json.dump(data, f)
            datafmt = {"date": str(datetime.now()), "index": self.index, "constants": data}
            with open("Backup_constants.jsonl", "a") as f:
                f.write(json.dumps(datafmt) + "\n")
        else:
            with open(self.Instance, "r") as f:
                return json.load(f)

    # ------------------------------------------------------------------ state helpers
    def parameters(self):
        """! Retrieves all current variables, constants and predictors

        @return  A dictionary with variables, constants and predictors
        """
        return {**self.variables, **self.constants, **self.predictors}

    def Calculate(self):
        """! Retrieves all current variables, constants and predictors,
            fills them into lambdafunctions and puts the results into predictors
        """
        with np.errstate(all="ignore"):
            self._calculate()

    def _calculate(self):
        env = self.parameters()
        for i in self.lambdaDict:
            args = [env[j] for j in self._argspec[i]]
            if self.Verbose >= 5:
                print("Calculating {}, gathering inputs {}".format(i, self.lambdaMap[i]))
            val = self.lambdaDict[i](*args)
            self.predictors[i] = val
            env[i] = val
            if self.Verbose >= 5:
                print("input {} gave {}".format(args, val))

    def loadVariables(self, varDict=None):
        """! Load a dictionary of variables and add in dt

        @param varDict  dictionary with new variables and values
        """
        self.variables["dt"] = self.dt
        if varDict is not None:
            if self.Verbose >= 4:
                print("Loading new variables: {}".format(varDict))
            self.variables.update(varDict)
        else:
            print("Error, expecting a dict in format: {}".format(self.variables))

    def loadConstants(self, constDict=None):
        """! Load a dictionary of constants and update solvelist too

        @param constDict  dictionary with new constants and values, or "best" to reload the stored ones
        """
        if constDict is None:
            print("Error, expecting a dict in format: {}".format(self.constants))
            return
        if constDict == "best":
            constDict = self.storeJson() or {}
        if self.Verbose >= 4:
            print("Loading new constants: {}".format(constDict))
        for i in constDict:
            self.constants[i] = constDict[i]
            if i in self.solveList:
                self.solveList[i] = constDict[i]

    def loadPredictors(self, constDict=None):
        """! Load a dictionary of predictors (also used as initial values for states not in the data)

        @param constDict  a dictionary with new predictors
        """
        if constDict is None:
            print("Error, expecting a dict in format: {}".format(self.predictors))
            return
        for i in constDict:
            if i in self.predictors:
                self.predictors[i] = constDict[i]
                self.initialPredictors[i] = constDict[i]

    def ArrayToConstants(self, Array):
        """! load an array of constants; expects same length and order as the solveList

        @param Array  An array ordered like self.solveList
        """
        copy = self.constants.copy()
        for i, x in enumerate(self.solveList):
            try:
                copy[x] = Array[i]
            except IndexError:
                if self.Verbose >= 2:
                    print("{} : index {} not defined in Array, not solved for!".format(x, i))
        self.loadConstants(copy)

    def dictToArray(self, Dict):
        """! convert dictionary to array"""
        return [Dict[i] for i in Dict]

    def dictSlice(self, index):
        """! return a dictionary slice from the loaded dataframe

        @param index  index from DF to return
        """
        if self._rows is None:
            return self.DF.iloc[index].to_dict()
        return self._rows[index]

    @property
    def SDF(self):
        """! The simulated predictors written by Simulate, as a DataFrame."""
        return pd.DataFrame(self._sdf_rows, columns=list(self.predictors))

    def writeSlice(self):
        """! write the current predictors to the SDF simulation buffer"""
        self._sdf_rows.append(dict(self.predictors))

    def resetIndex(self):
        """! reset the index to 0 and the predictors to their initial values"""
        self.index = 0
        self.predictors.update(self.initialPredictors)
        if self._rows:
            self.loadVariables(self._rows[0])

    # ------------------------------------------------------------------ data
    def loadData(self, df, initPredictors=True):
        """! Load pandas dataframe for simulation/prediction/parameter fitting

        @param df  pandas dataframe to load, this will also define datalength
        @param initPredictors  Boolean which fills the predictor dictionary with initial values from the dataframe
        """
        self.DF = df
        self._rows = df.to_dict("records")
        self._columns = list(df.columns)
        self.dataLength = len(df) - 1
        self._sdf_rows = []
        if initPredictors:
            for i in self.predictors:
                if i in df.columns:
                    self.initialPredictors[i] = df[i].iloc[0]
        self.resetIndex()

    def resampleData(self, timeStep):
        """! Internal dataframe resampler; only works when the loaded data uses a datetime index!

        @param timeStep  Resample step in seconds
        """
        df = self.DF.resample("{}s".format(timeStep)).mean().interpolate().bfill().ffill()
        self.dt = timeStep
        self.loadData(df, initPredictors=True)

    # ------------------------------------------------------------------ fast path
    def run(self, params=None, start=0, stop=None, err=None, reset_every=None, initial=None,
            outputs=None, row_mask=None):
        """! Fast simulation over the loaded data, without changing internal state.

        At step i the inputs come from data row i and the states from the previous step;
        the result is the value predicted for row i+1 (same convention as Simulate).

        @param params  dict of constants to use (defaults to self.constants)
        @param start, stop  row range to simulate (stop exclusive, default = end of data)
        @param err  name of the predictor to compare with the data column of the same name
        @param reset_every  None = free-running simulation. k = take states from the measured
                            data every k steps (k=1 is one-step-ahead prediction)
        @param initial  dict of initial predictor values overriding the data/defaults
        @param outputs  list of predictor names to return (default all)
        @param row_mask  optional boolean array (length = stop-start); rows where it is False
                         get NaN residuals so they do not count toward the fit score, but the
                         simulation still runs through them (preserves time continuity for
                         state-space models when filtering data for a case)

        @return dict with "index" (row numbers), one array per output, and when err is given
                "measured", "residual" (measured - predicted) and "ok" (False on numeric failure)
        """
        rows = self._rows
        if rows is None:
            raise RuntimeError("No data loaded; call loadData first")
        n = len(rows)
        stop = n if stop is None else min(stop, n)
        if stop - start < 2:
            raise ValueError("Need at least two rows to simulate")
        consts = dict(self.constants)
        if params:
            consts.update(params)
        names = list(self.lambdaDict)
        funcs = [self.lambdaDict[k] for k in names]
        specs = [self._argspec[k] for k in names]
        outputs = names if outputs is None else outputs
        data_cols = set(self._columns)

        state = dict(self.initialPredictors)
        for k in names:
            if k in data_cols:
                v = rows[start][k]
                if v == v:  # not NaN
                    state[k] = v
        if initial:
            state.update(initial)

        out = {k: np.full(stop - start, np.nan) for k in outputs}
        for k in outputs:
            out[k][0] = state.get(k, np.nan)
        ok = True
        dt = self.dt
        # numpy warnings (e.g. division by zero) would otherwise try to import inside the sandboxed
        # model evaluation; inf/nan results are handled below as a failed simulation
        try:
            with np.errstate(all="ignore"):
                self._run_loop(rows, names, funcs, specs, outputs, data_cols, state, out, consts, start, stop,
                               reset_every, dt)
        except _StopRun:
            ok = False
        if ok:
            for k in outputs:
                if not np.all(np.isfinite(out[k][~np.isnan(out[k])])):
                    ok = False
                    break
        result = {"index": np.arange(start, stop), "ok": ok}
        result.update(out)
        if err is not None:
            meas = np.array([r.get(err, np.nan) for r in rows[start:stop]], dtype=float)
            pred = out[err] if err in out else np.full(stop - start, np.nan)
            res = meas - pred
            res[0] = np.nan  # the first value is the initial condition, not a prediction
            if row_mask is not None:
                mask = np.asarray(row_mask, dtype=bool)
                if len(mask) == len(res):
                    res[~mask] = np.nan  # filtered-out rows do not count toward the score
            if not ok:
                res[~np.isfinite(res)] = 1e9
            result["measured"] = meas
            result["residual"] = res
        return result

    @staticmethod
    def _run_loop(rows, names, funcs, specs, outputs, data_cols, state, out, consts, start, stop, reset_every, dt):
        for step, i in enumerate(range(start, stop - 1)):
            row = rows[i]
            if reset_every and step % reset_every == 0 and step > 0:
                for k in names:
                    if k in data_cols:
                        v = row[k]
                        if v == v:
                            state[k] = v
            env = dict(row)
            env["dt"] = dt
            env.update(consts)
            env.update(state)
            try:
                for k, f, spec in zip(names, funcs, specs):
                    v = f(*[env[a] for a in spec])
                    env[k] = v
                    state[k] = v
            except (OverflowError, ZeroDivisionError, ValueError, TypeError):
                raise _StopRun()
            for k in outputs:
                out[k][step + 1] = state[k]

    def objective(self, values, err, metric="sae", start=0, stop=None, reset_every=None, row_mask=None):
        """! Score for an array of parameter values ordered like solveList."""
        params = dict(zip(self.solveList, values))
        r = self.run(params, start=start, stop=stop, err=err, reset_every=reset_every, outputs=[err],
                     row_mask=row_mask)
        s = score(r["residual"], metric)
        return s if math.isfinite(s) else 1e30

    def fit(self, err, method="differential_evolution", bounds=None, metric="rmse", start=0, stop=None,
            reset_every=None, maxiter=200, progress=None, seed=None, row_mask=None):
        """! Fit the parameters in solveList and load the best ones into constants.

        @param err  predictor/data column to fit on
        @param method  one of METHODS
        @param bounds  {"name": [min, max]} for parameters in solveList (required for global/grid methods)
        @param metric  "sae", "mae", "rmse" or "sse"
        @param start, stop  training row range
        @param progress  optional callable(evals, best_score, best_params) -> return True to cancel
        @param row_mask  optional boolean array; rows where it is False do not count toward the
                         score (simulation still runs through them, preserving time continuity)

        @return dict with best params, score, number of evaluations and the convergence history
        """
        names = list(self.solveList)
        if not names:
            raise ValueError("Nothing to fit: mark at least one parameter with $")
        x0 = np.array([float(self.solveList[n]) for n in names])
        bnds = None
        if bounds:
            missing = [n for n in names if n not in bounds]
            if missing:
                raise ValueError("Missing bounds for {}".format(", ".join(missing)))
            bnds = [(float(bounds[n][0]), float(bounds[n][1])) for n in names]
            for (lo, hi), n in zip(bnds, names):
                if not lo < hi:
                    raise ValueError("Lower bound must be below upper bound for {}".format(n))
            x0 = np.array([min(max(v, lo), hi) for v, (lo, hi) in zip(x0, bnds)])
        history = []
        best = {"score": float("inf"), "x": x0.copy()}
        t0 = time.time()

        def f(x):
            s = self.objective(x, err, metric, start, stop, reset_every, row_mask=row_mask)
            if s < best["score"]:
                best["score"], best["x"] = s, np.array(x, dtype=float)
            history.append(best["score"])
            if progress is not None and progress(len(history), best["score"], dict(zip(names, map(float, best["x"])))):
                raise FitCancelled()
            return s

        cancelled = False
        try:
            if method == "differential_evolution":
                if not bnds:
                    raise ValueError("Differential evolution needs bounds for every parameter")
                differential_evolution(f, bnds, maxiter=maxiter, popsize=10, tol=1e-8, seed=seed,
                                       polish=True, x0=x0, updating="immediate")
            elif method == "least_squares":
                def resid(x):
                    f(x)
                    out = self.run(dict(zip(names, x)), start=start, stop=stop, err=err,
                                   reset_every=reset_every, outputs=[err], row_mask=row_mask)
                    r = out["residual"].copy()
                    r[np.isnan(out["measured"])] = 0.0  # gaps in the data: no penalty
                    if row_mask is not None:
                        mask = np.asarray(row_mask, dtype=bool)
                        if len(mask) == len(r):
                            r[~mask] = 0.0  # filtered-out rows: no penalty (not 1e9!)
                    r[0] = 0.0
                    return np.nan_to_num(r, nan=1e9, posinf=1e9, neginf=-1e9)
                lsq_b = (np.array([b[0] for b in bnds]), np.array([b[1] for b in bnds])) if bnds else (-np.inf, np.inf)
                x_start = np.clip(x0, lsq_b[0] + 1e-12, lsq_b[1] - 1e-12) if bnds else x0
                least_squares(resid, x_start, bounds=lsq_b, max_nfev=maxiter * len(names) * 10)
            elif method == "grid":
                if not bnds:
                    raise ValueError("Grid search needs bounds for every parameter")
                per = max(2, int(round(min(maxiter, 4000) ** (1.0 / len(names)))))
                axes = [np.linspace(lo, hi, per) for lo, hi in bnds]
                for combo in itertools.product(*axes):
                    f(np.array(combo))
            elif method == "evolver":
                rng = random.Random(seed)
                x = best["x"].copy()
                f(x)
                for _ in range(maxiter):
                    for k in range(len(names)):
                        trial = best["x"].copy()
                        trial[k] = trial[k] * (1 + rng.uniform(-0.1, 0.1)) + rng.gauss(0, 1e-9)
                        if bnds:
                            trial[k] = min(max(trial[k], bnds[k][0]), bnds[k][1])
                        f(trial)
            else:
                minimize(f, x0, method=method, bounds=bnds,
                         options={"maxiter": maxiter * len(names) * 10})
        except FitCancelled:
            cancelled = True
        best_params = dict(zip(names, map(float, best["x"])))
        self.loadConstants(best_params)
        self.storeJson(self.constants)
        at_bound = []
        if bnds:
            for n, (lo, hi) in zip(names, bnds):
                span = hi - lo
                if abs(best_params[n] - lo) < 1e-3 * span or abs(best_params[n] - hi) < 1e-3 * span:
                    at_bound.append(n)
        try:
            unc = self.uncertainty(err, best_params, start=start, stop=stop, reset_every=reset_every,
                                   row_mask=row_mask)
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
            unc = None
        return {"params": best_params, "score": best["score"], "metric": metric, "evals": len(history),
                "uncertainty": unc,
                "history": history, "seconds": time.time() - t0, "cancelled": cancelled,
                "at_bound": at_bound, "method": method}

    def uncertainty(self, err, params, start=0, stop=None, reset_every=None, row_mask=None):
        """! Standard errors, 95% intervals, correlations and AIC/BIC at the given parameters.

        Uses the finite-difference Jacobian of the residuals (Gauss-Newton approximation of the
        covariance, sigma^2 (J^T J)^-1). Assumes independent residuals; with autocorrelated residuals
        the intervals are too narrow.
        """
        names = list(params)
        x = np.array([float(params[n]) for n in names])

        def resid(v):
            r = self.run(dict(zip(names, v)), start=start, stop=stop, err=err, reset_every=reset_every,
                         outputs=[err], row_mask=row_mask)["residual"]
            return r

        r0 = resid(x)
        ok = np.isfinite(r0)
        r = r0[ok]
        n, k = r.size, len(names)
        if n <= k:
            raise ValueError("not enough data points")
        J = np.empty((n, k))
        for j in range(k):
            h = 1e-6 * max(abs(x[j]), 1e-6)
            xp, xm = x.copy(), x.copy()
            xp[j] += h
            xm[j] -= h
            J[:, j] = (resid(xp)[ok] - resid(xm)[ok]) / (2 * h)
        sse = float(np.sum(r ** 2))
        sigma2 = sse / (n - k)
        cov = sigma2 * np.linalg.pinv(J.T @ J)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
        with np.errstate(all="ignore"):
            corr = cov / np.outer(se, se)
        ll = n * math.log(sse / n) if sse > 0 else -1e300
        return {"names": names, "n": n, "sse": sse,
                "se": dict(zip(names, se.tolist())),
                "ci95": {nm: [float(x[i] - 1.96 * se[i]), float(x[i] + 1.96 * se[i])] for i, nm in enumerate(names)},
                "corr": np.nan_to_num(corr).tolist(),
                "aic": ll + 2 * k, "bic": ll + k * math.log(n)}

    def sweep(self, name, lo, hi, err, n=41, metric="rmse", start=0, stop=None, reset_every=None,
              row_mask=None):
        """! Score as a function of one parameter, others fixed at their current value.
        Shows how well determined a fitted parameter is (sharp valley = well determined).
        ``row_mask`` optionally restricts the score without removing simulation rows.
        """
        names = list(self.solveList)
        base = [float(self.constants[k]) for k in names]
        k = names.index(name)
        xs = np.linspace(lo, hi, n)
        ys = []
        for v in xs:
            x = list(base)
            x[k] = v
            ys.append(self.objective(x, err, metric, start, stop, reset_every, row_mask=row_mask))
        return xs.tolist(), ys

    # ------------------------------------------------------------------ original API
    def scipyOptimize(self, constraints=None, err=None, steps=None, iterations=1000, solver=None, lsq=False):
        """! Do parameter optimization with scipy.optimize (kept for existing scripts; see fit()).

        @param constraints  {"name": [min, max]} for parameters in the solveList
        @param err  Name of variable to track as error
        @param iterations  amount of allowed solver iterations
        @param solver  scipy.optimize.minimize method, default Nelder-Mead
        @param lsq  treat problem as least-squares problem

        @return  the fit() result dict (params, score, history, ...)
        """
        if err is None:
            raise ValueError("err is required")
        method = "least_squares" if lsq else (solver or "Nelder-Mead")
        stop = None if steps is None else steps + 1
        return self.fit(err, method=method, bounds=constraints, metric="sae", stop=stop,
                        maxiter=max(1, iterations // 10))

    def BulkError(self, params, err, Iterations=None):
        """! Accumulated absolute error of a full simulation with the given parameter array

        @param params: parameter array ordered like solveList
        @param err: error objective
        @param Iterations: number of steps to simulate (default whole dataset)
        """
        if self.Verbose >= 3:
            print(params, err)
        for i, x in enumerate(self.solveList):
            self.constants[x] = params[i]
            self.solveList[x] = params[i]
        stop = None if Iterations is None else int(Iterations) + 1
        return self.objective(list(params), err, "sae", 0, stop)

    def parameterSearchMap(self, constraints=None, err=None, ims=4, steps=None):
        """! Do parameter search over a defined area: every combination of ims values per parameter

        @param constraints  {"name": [min, max]}
        @param err  Name of variable to track as error
        @param ims  values to test per parameter (including min and max)
        @param steps  steps to simulate per combination (default whole dataset)

        @return  The error array in the format of [index,error,y,ypred,c0,c1,cn....]
        """
        if constraints is None or err is None:
            print("Provide constraints!")
            return None
        self.constraints = {k: list(v) for k, v in constraints.items()}
        grid = []
        for i in self.constraints:
            lo, hi = self.constraints[i][0], self.constraints[i][1]
            grid.append(list(np.linspace(lo, hi, ims)))
        self.pSearchMap = list(itertools.product(*grid))
        if self.Verbose >= 1:
            print("{} parameter sets were generated and will be tested".format(len(self.pSearchMap)))
        steps = self.dataLength if steps is None else steps
        for combo in self.pSearchMap:
            for j, x in enumerate(self.constraints):
                self.constants[x] = combo[j]
            self.resetIndex()
            self.Simulate(steps, err=err, write=False)
        return self.error

    def Fiddler(self, curr, previousR, currentR, constantIndex):
        """! Parameter transformer: random step, biased towards the direction that improved the error"""
        sign = random.randint(0, 10)
        if previousR[1] < currentR[1]:
            if previousR[constantIndex] < currentR[constantIndex]:
                sign = 1 if sign > 9 else -1
            else:
                sign = -1 if sign > 9 else 1
        else:
            sign = -1 if sign > 5 else 1
        Amount = (random.randint(1, 1000) / 999) * 0.1
        return curr + (curr * Amount * sign)

    def BulkEvolver(self, err, constraints=None, N=10, repeats=25, Iterations=None):
        """! The original whole-dataset random walk optimizer.

        @return  list of [error, c0, c1, ...] sorted best first
        """
        Errorlist = []
        params = self.dictToArray(self.solveList)
        error = self.BulkError(params, err, Iterations=Iterations)
        Errorlist.append([error] + list(self.solveList.values()))
        for k in range(repeats):
            for constantIndex, j in enumerate(self.solveList):
                Errorlist.sort()
                if self.Verbose >= 2:
                    print("Best error: {}-{} - {}".format(k, j, Errorlist[0]))
                self.ArrayToConstants(Errorlist[0][1:])
                for i in range(N):
                    params = self.dictToArray(self.solveList)
                    error = self.BulkError(params, err, Iterations=Iterations)
                    Errorlist.append([error] + list(self.solveList.values()))
                    p0 = self.Fiddler(params[constantIndex], [0] + Errorlist[-2], [0] + Errorlist[-1], 2 + constantIndex)
                    if constraints is not None and j in constraints:
                        lo, hi = constraints[j][0], constraints[j][1]
                        if p0 < lo:
                            p0 = lo + abs(lo * 0.2)
                        elif p0 > hi:
                            p0 = hi - abs(hi * 0.2)
                    self.solveList[j] = p0
        Errorlist.sort()
        self.ArrayToConstants(Errorlist[0][1:])
        self.storeJson(self.constants)
        if self.Verbose >= 1:
            print("Best parameters found so far: {}".format(Errorlist[0]))
        return Errorlist

    def Evolver(self, err, N=10):
        """! Evolution inspired step-wise parameter search (original algorithm)

        @return  The error array in the format of [index,error,y,ypred,c0,c1,cn....]
        """
        if not self.error:
            self.Simulate(1, err)
        for constantIndex, j in enumerate(self.solveList):
            p0 = self.solveList[j]
            R = self.error[-1].copy()
            for i in range(N):
                pOld = p0
                ROld = self.error[-1].copy()
                p0 = self.Fiddler(pOld, ROld, R, 4 + constantIndex)
                self.constants[j] = p0
                R = self.Simulate(1, err=err, write=False)[-1]
                if R[1] < ROld[1]:
                    self.solveList[j] = p0
                else:
                    p0 = pOld
        return self.error

    def stepIndex(self):
        """! Step through the index and reset it once datalength is exceeded"""
        self.index += 1
        if self.index > self.dataLength:
            self.resetIndex()

    def AnalyzeErrors(self):
        """! For every index the lowest error found in the error array

        @return  An array with errors in the format of [index,error,yreal,ypred,c0,c1,cn....]
        """
        best = {}
        for x in self.error:
            idx = x[0]
            if idx not in best or x[1] < best[idx][1]:
                best[idx] = list(x)
        errors = [best[i] for i in range(self.dataLength) if i in best]
        self.storeJson(self.constants)
        return errors

    def plotError(self, All=False):
        """! 3D plot of the error array per parameter (plotly, written to Mufit_Error_<name>.html)"""
        import plotly.graph_objects as go
        df = pd.DataFrame(self.error if All else self.AnalyzeErrors(), columns=self.columns)
        for i in self.solveList:
            fig = go.Figure(data=[go.Scatter3d(x=df["index"], y=df["error"], z=df[i], mode="lines")])
            fig.update_layout(scene=dict(xaxis_title="index", yaxis_title="error", zaxis_title=i),
                              width=900, margin=dict(r=20, b=10, l=10, t=10))
            fig.write_html("Mufit_Error_{}.html".format(i), auto_open=False)
            fig.show()

    def setSolveList(self, Array=None, Dict=None):
        """! Set the constants to solve, can take an array of indexes/names or dict with new values"""
        if Array is not None:
            idx = isinstance(Array[0], int)
            self.solveList = {x: self.constants[x] for i, x in enumerate(self.constants)
                              if (i in Array if idx else x in Array)}
        elif Dict is not None:
            self.solveList = Dict.copy()

    def Simulate(self, steps, err=None, write=True):
        """! Apply the model (Calculate) step by step to the loaded data (original API)

        @param steps  amount of steps to simulate
        @param err  name of predictor (and dataframe column) used for error determination
        @param write  if False, nothing is written to SDF

        @return  The error array [index,error,y,ypred,c0,c1,cn....] if err is defined, otherwise True
        """
        for i in range(steps):
            try:
                self.loadVariables(self.dictSlice(self.index))
                self.Calculate()
            except (OverflowError, ZeroDivisionError):
                if self.Verbose >= 1:
                    print("Overflow for i:{}-{}".format(self.index, self.constants))
                self.resetIndex()
            if write:
                self.writeSlice()
            self.stepIndex()
            if err is not None:
                try:
                    y = self.dictSlice(self.index)[err]
                    self.error.append([self.index, abs(y - self.predictors[err]), y, self.predictors[err],
                                       *self.dictToArray(self.constants)])
                except OverflowError:
                    self.error.append([self.index, 10 ** 9, None, None, *self.dictToArray(self.constants)])
        return self.error if err is not None else True

    def SimSolve(self, steps, repeats, err):
        """! Subsequent simulating and evolution based algorithm"""
        for i in range(repeats):
            self.Simulate(steps, err)
            self.Evolver(err, steps)
        return self.error


def main():
    """! Example: fit the built-in test case and print the result"""
    a = MultiFitter(verbose=0)
    a.loadData(SimThis)
    a.loadConstants({"C": 120.0, "U": 1.0})
    a.dt = 60.0
    res = a.fit("Tobj", method="Nelder-Mead", metric="rmse")
    print("Best parameters: {} (rmse {:.4f})".format(res["params"], res["score"]))
