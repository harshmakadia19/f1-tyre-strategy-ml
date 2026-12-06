"""Experiments E1-E6 (plan Section 9). Each function saves a CSV in
reports/results/ and returns the table so notebooks can plot it."""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, RandomizedSearchCV

from . import config, models
from .evaluate import (best_f1_threshold, classification_metrics, regression_metrics,
                       stop_hit_rate)
from .features import DEG_FEATURES, PIT_FEATURES
from .splits import adaptation_splits, era_split, group_kfold, leave_one_circuit_out

RES = config.RESULTS_DIR
PARAMS_FILE = RES / "best_params.json"


def _save(df: pd.DataFrame, name: str) -> pd.DataFrame:
    df.to_csv(RES / f"{name}.csv", index=False)
    return df


def load_tables():
    deg = pd.read_parquet(config.PROCESSED_DIR / "deg.parquet")
    pit = pd.read_parquet(config.PROCESSED_DIR / "pit.parquet")
    return deg, pit


# ---------------------------------------------------------------------------
# Hyper-parameter tuning (inner GroupKFold on 2022-2025 only)
# ---------------------------------------------------------------------------
def tune_degradation(deg: pd.DataFrame, n_iter: int = config.N_SEARCH_ITER) -> dict:
    """RandomizedSearchCV with GroupKFold by race, on the old era only.

    2026 is never used for tuning, so E2/E3 test sets stay untouched.
    """
    old = deg[deg["Season"].isin(config.OLD_ERA)]
    X, y, groups = old[DEG_FEATURES], old["deg_delta"], old["RaceId"]
    base = models.make_regressors(DEG_FEATURES)
    best = {}
    for name in ["Ridge", "XGBoost", "Random Forest"]:
        t = time.time()
        est = base[name]
        Xs, ys, gs = X, y, groups
        it = n_iter
        if name == "Random Forest":     # RF is slow: tune on half of the races
            races = groups.unique()
            keep = groups.isin(np.random.default_rng(0).choice(races, len(races) // 2, replace=False))
            Xs, ys, gs, it = X[keep], y[keep], groups[keep], max(4, n_iter // 2)
            est = clone(est).set_params(n_estimators=100)
        search = RandomizedSearchCV(est, models.REG_SEARCH_SPACES[name], n_iter=it,
                                    cv=GroupKFold(config.N_INNER_FOLDS),
                                    scoring="neg_mean_absolute_error",
                                    random_state=config.RANDOM_STATE, n_jobs=1)
        search.fit(Xs, ys, groups=gs)
        p = search.best_params_
        if name == "Ridge":
            p = {"alpha": p["model__alpha"]}
        best[name] = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in p.items()}
        print(f"  tuned {name:<14} MAE={-search.best_score_:.4f}  {best[name]}  ({time.time()-t:.0f}s)")
    return best


def tune_pit(pit: pd.DataFrame, n_iter: int = config.N_SEARCH_ITER) -> dict:
    X, y, groups = pit[PIT_FEATURES], pit["pit_within_2"], pit["RaceId"]
    pw = float((y == 0).sum() / (y == 1).sum())
    from xgboost import XGBClassifier
    est = XGBClassifier(tree_method="hist", n_jobs=4, random_state=config.RANDOM_STATE,
                        scale_pos_weight=pw, eval_metric="aucpr")
    search = RandomizedSearchCV(est, models.CLF_SEARCH_SPACES["XGBoost"], n_iter=n_iter,
                                cv=GroupKFold(config.N_INNER_FOLDS), scoring="average_precision",
                                random_state=config.RANDOM_STATE, n_jobs=1)
    search.fit(X, y, groups=groups)
    p = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in search.best_params_.items()}
    print(f"  tuned XGBoost classifier PR-AUC={search.best_score_:.4f} {p}")
    return {"XGBoost": p}


def get_params(deg=None, pit=None, retune: bool = False) -> dict:
    if PARAMS_FILE.exists() and not retune:
        return json.loads(PARAMS_FILE.read_text())
    params = {"degradation": tune_degradation(deg), "pit": tune_pit(pit)}
    PARAMS_FILE.write_text(json.dumps(params, indent=2))
    return params


# ---------------------------------------------------------------------------
# E1 / E2 / E3 / E4: degradation
# ---------------------------------------------------------------------------
def _fit_predict(est, train, test, features=DEG_FEATURES, target="deg_delta"):
    m = clone(est)
    m.fit(train[features], train[target])
    return m, m.predict(test[features])


def run_e1(deg, params):
    """Within-era baseline: GroupKFold by race on 2022-2025."""
    old = deg[deg["Season"].isin(config.OLD_ERA)].reset_index(drop=True)
    folds, _ = group_kfold(old)
    regs = models.make_regressors(DEG_FEATURES, params)
    rows, oof = [], {n: np.zeros(len(old)) for n in regs}
    for fi, (tr, te) in enumerate(folds):
        for name, est in regs.items():
            _, pred = _fit_predict(est, old.iloc[tr], old.iloc[te])
            oof[name][te] = pred
            rows.append({"model": name, "fold": fi, **regression_metrics(old["deg_delta"].iloc[te], pred)})
    per_fold = pd.DataFrame(rows)
    _save(per_fold, "e1_per_fold")
    summary = per_fold.groupby("model")[["MAE", "RMSE", "R2"]].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    preds = old[["RaceId", "Season", "Circuit", "Compound", "tyre_life", "deg_delta"]].copy()
    for n in regs:
        preds[f"pred_{n}"] = oof[n]
    preds.to_parquet(RES / "e1_oof_predictions.parquet")
    return _save(summary, "e1_summary"), preds


def run_e2(deg, params):
    """Cross-regulation test: train 2022-2025, test 2026. Also an in-era
    2026 reference (GroupKFold within 2026) to measure the size of the shift."""
    tr, te = era_split(deg)
    train, test = deg.iloc[tr], deg.iloc[te]
    regs = models.make_regressors(DEG_FEATURES, params)
    rows, fitted = [], {}
    preds = test[["RaceId", "Circuit", "Compound", "tyre_life", "deg_delta", "track_temp", "RoundOrder"]].copy()
    for name, est in regs.items():
        m, pred = _fit_predict(est, train, test)
        fitted[name] = m
        preds[f"pred_{name}"] = pred
        rows.append({"model": name, "setting": "Train 2022-25 -> test 2026", **regression_metrics(test["deg_delta"], pred)})
    # In-era reference: how well can we do on 2026 with 2026 data?
    new = deg[deg["Season"].isin(config.NEW_ERA)].reset_index(drop=True)
    folds, _ = group_kfold(new)
    for name, est in regs.items():
        p = np.zeros(len(new))
        for a, b in folds:
            _, p[b] = _fit_predict(est, new.iloc[a], new.iloc[b])
        rows.append({"model": name, "setting": "Within 2026 (GroupKFold)", **regression_metrics(new["deg_delta"], p)})
    preds.to_parquet(RES / "e2_predictions.parquet")
    joblib.dump(fitted["XGBoost"], RES / "xgb_old_era.joblib")
    return _save(pd.DataFrame(rows), "e2_cross_regulation"), preds, fitted


def run_e3(deg, params):
    """Adaptation curve: how many 2026 races are needed to recover?"""
    splits = adaptation_splits(deg)
    regs = models.make_regressors(DEG_FEATURES, params)
    rows = []
    for n, s in splits.items():
        test = deg.iloc[s["test"]]
        for name in ["Ridge", "Random Forest", "XGBoost"]:
            _, pred = _fit_predict(regs[name], deg.iloc[s["old_plus_new"]], test)
            rows.append({"model": name, "N_2026_races": n, "training": "2022-25 + first N of 2026",
                         **regression_metrics(test["deg_delta"], pred)})
            if n > 0:
                _, pred = _fit_predict(regs[name], deg.iloc[s["new_only"]], test)
                rows.append({"model": name, "N_2026_races": n, "training": "first N of 2026 only",
                             **regression_metrics(test["deg_delta"], pred)})
    return _save(pd.DataFrame(rows), "e3_adaptation")


def run_e4(deg, params):
    """Leave-one-circuit-out over all seasons."""
    folds, groups = leave_one_circuit_out(deg)
    regs = models.make_regressors(DEG_FEATURES, params)
    regs["Random Forest"].set_params(n_estimators=100)
    rows = []
    for tr, te in folds:
        circuit = groups[te][0]
        for name in ["Mean baseline", "Ridge", "Random Forest", "XGBoost"]:
            _, pred = _fit_predict(regs[name], deg.iloc[tr], deg.iloc[te])
            rows.append({"model": name, "circuit": circuit, **regression_metrics(deg["deg_delta"].iloc[te], pred)})
    return _save(pd.DataFrame(rows), "e4_leave_one_circuit_out")


def fuel_sensitivity(raw, params):
    """Re-run E1 (XGBoost, 3 folds) and E2 with different fuel penalties (s/kg)."""
    from .features import build_all
    rows = []
    est = models.make_regressors(DEG_FEATURES, params)["XGBoost"]
    for k in config.FUEL_SENSITIVITY:
        deg_k, _, _ = build_all(raw, fuel_s_per_kg=k)
        old = deg_k[deg_k["Season"].isin(config.OLD_ERA)].reset_index(drop=True)
        folds, _ = group_kfold(old, n_splits=3)
        maes = []
        for a, b in folds:
            _, p = _fit_predict(est, old.iloc[a], old.iloc[b])
            maes.append(np.mean(np.abs(old["deg_delta"].iloc[b] - p)))
        tr, te = era_split(deg_k)
        _, p = _fit_predict(est, deg_k.iloc[tr], deg_k.iloc[te])
        slope = np.polyfit(deg_k["tyre_life"], deg_k["deg_delta"], 1)[0]
        rows.append({"fuel_penalty_s_per_kg": k, "E1_MAE": np.mean(maes),
                     "E2_MAE": np.mean(np.abs(deg_k["deg_delta"].iloc[te] - p)),
                     "mean_deg_slope_s_per_lap": slope})
    return _save(pd.DataFrame(rows), "fuel_sensitivity")


# ---------------------------------------------------------------------------
# E5: pit stops
# ---------------------------------------------------------------------------
def run_e5(pit, params):
    """GroupKFold by race over 2022-2026, comparing imbalance strategies.

    The tuned threshold is chosen on an inner validation split of the
    training races (never on the test fold).
    """
    pit = pit.reset_index(drop=True)
    folds, _ = group_kfold(pit)
    p = params.get("pit", {})
    rows, oof = [], {}
    for fi, (tr, te) in enumerate(folds):
        train, test = pit.iloc[tr], pit.iloc[te]
        ytr, yte = train["pit_within_2"], test["pit_within_2"]
        pw = float((ytr == 0).sum() / (ytr == 1).sum())
        clfs = models.make_classifiers(PIT_FEATURES, pw, p)
        for name, est in clfs.items():
            thr = 0.5
            if est == "smote":
                m = models.make_smote_xgb(p).fit(train[PIT_FEATURES], ytr)
            elif est == "threshold":
                # inner split by race for threshold selection
                races = train["RaceId"].unique()
                val_races = np.random.default_rng(fi).choice(races, len(races) // 5, replace=False)
                inner_tr, inner_val = train[~train["RaceId"].isin(val_races)], train[train["RaceId"].isin(val_races)]
                m0 = clone(clfs["XGBoost + weights"]).fit(inner_tr[PIT_FEATURES], inner_tr["pit_within_2"])
                thr = best_f1_threshold(inner_val["pit_within_2"], m0.predict_proba(inner_val[PIT_FEATURES])[:, 1])
                m = clone(clfs["XGBoost + weights"]).fit(train[PIT_FEATURES], ytr)
            else:
                m = clone(est).fit(train[PIT_FEATURES], ytr)
            proba = m.predict_proba(test[PIT_FEATURES])[:, 1]
            oof.setdefault(name, np.zeros(len(pit)))[te] = proba
            met = classification_metrics(yte.values, proba, thr)
            met.update(stop_hit_rate(test, proba, thr))
            rows.append({"model": name, "fold": fi, **met})
        print(f"  E5 fold {fi} done")
    per_fold = pd.DataFrame(rows)
    _save(per_fold, "e5_per_fold")
    summary = per_fold.groupby("model").mean(numeric_only=True).drop(columns="fold").reset_index()
    summary = summary.sort_values("PR-AUC", ascending=False)
    preds = pit[["RaceId", "Season", "Driver", "LapNumber", "pit_in", "pit_within_2", "Compound", "tyre_life"]].copy()
    for n, v in oof.items():
        preds[f"proba_{n}"] = v
    preds.to_parquet(RES / "e5_oof_predictions.parquet")
    return _save(summary, "e5_summary"), preds


# ---------------------------------------------------------------------------
# E6: strategy simulation
# ---------------------------------------------------------------------------
def train_sim_model(deg, params):
    """XGBoost on all seasons with a monotone constraint: degradation may
    not decrease with tyre age (trees otherwise extrapolate flat or noisy)."""
    from xgboost import XGBRegressor
    xp = dict(params["degradation"]["XGBoost"])
    mono = tuple(1 if f in ("tyre_life", "stint_lap") else 0 for f in DEG_FEATURES)
    m = XGBRegressor(tree_method="hist", n_jobs=4, random_state=config.RANDOM_STATE,
                     objective="reg:absoluteerror", monotone_constraints=mono, **xp)
    m.fit(deg[DEG_FEATURES], deg["deg_delta"])
    joblib.dump(m, RES / "xgb_sim_model.joblib")
    return m


def run_e6(deg, ctx, params, multipliers=config.DEG_MULTIPLIERS, scale_caps: bool = True, model=None):
    """E6. ``scale_caps=False`` is the sensitivity run where stint-length
    limits stay at their 2026 values (results saved with suffix _fixedcaps)."""
    suffix = "" if scale_caps else "_fixedcaps"
    from .strategy_sim import (StrategySimulator, actual_stops, estimate_compound_offsets,
                               estimate_pit_loss, final_field_slopes, stint_caps)
    model = model if model is not None else train_sim_model(deg, params)
    pit_loss = estimate_pit_loss(ctx)
    off_race, off_glob = estimate_compound_offsets(deg)
    field = final_field_slopes(deg)
    field_glob = field.groupby(level=1).median().to_dict()
    caps = stint_caps(ctx)
    actual = actual_stops(ctx)
    d26 = deg[deg["Season"] == 2026]
    circ = d26.groupby("RaceId").agg(track_temp=("track_temp", "median"), air_temp=("air_temp", "median"),
                                     humidity=("humidity", "median"), lap_time_ref=("lap_time_ref", "first"),
                                     total_laps=("total_laps", "first"), Circuit=("Circuit", "first"),
                                     EventName=("EventName", "first"), RoundOrder=("RoundOrder", "first"))
    rows, all_strats = [], []
    for race_id, c in circ.iterrows():
        offs = {}
        for comp in ["SOFT", "MEDIUM"]:
            r = off_race[(off_race["RaceId"] == race_id) & (off_race["Compound"] == comp)]
            offs[comp] = float(r["offset"].iloc[0]) if len(r) else float(off_glob[comp])
        pl = float(pit_loss.get(race_id, pit_loss.median()))
        fs = {comp: float(field.get((race_id, comp), field_glob.get(comp, 0.0)))
              for comp in ["SOFT", "MEDIUM", "HARD"]}
        sim = StrategySimulator(model, DEG_FEATURES, c, offs, pl, caps, field_slopes=fs)
        for m in multipliers:
            best = sim.best_strategies(m, scale_caps=scale_caps)
            best["RaceId"], best["multiplier"] = race_id, m
            all_strats.append(best)
            top = best.loc[best["time"].idxmin()]
            t1 = best.loc[best["stops"] == 1, "time"]
            t2 = best.loc[best["stops"] == 2, "time"]
            one_stop_possible = len(t1) > 0
            rows.append({"RaceId": race_id, "EventName": c["EventName"], "Circuit": c["Circuit"],
                         "one_stop_possible": one_stop_possible,
                         "RoundOrder": c["RoundOrder"], "multiplier": m, "best_stops": int(top["stops"]),
                         "best_strategy": top["strategy"], "pit_loss": pl,
                         "offset_soft": offs["SOFT"], "offset_medium": offs["MEDIUM"],
                         "two_stop_gain_s": (float(t1.iloc[0]) - float(t2.iloc[0])) if len(t1) and len(t2) else np.nan})
        print(f"  E6 {c['EventName']:<26} done")
    res = pd.DataFrame(rows).merge(actual[["RaceId", "winner_stops", "median_stops", "share_one_stop"]],
                                   on="RaceId", how="left")
    _save(pd.concat(all_strats, ignore_index=True), "e6_all_strategies" + suffix)
    meta = pd.DataFrame({"compound": list(caps.keys()), "max_stint_laps": list(caps.values())})
    _save(meta, "e6_stint_caps")
    _save(off_glob.rename("offset_vs_hard_s").reset_index(), "e6_compound_offsets")
    return _save(res, "e6_strategy" + suffix), model


def run_ablation(deg, params):
    """Which feature groups matter? E1 (5-fold) and E2 for XGBoost with
    groups of features removed. Answers: is the race-so-far slope what makes
    the model robust to the regulation change?"""
    groups = {
        "All features": [],
        "No race-so-far slope (pre-race features only)": ["field_slope"],
        "No weather": ["track_temp", "air_temp", "humidity"],
        "No traffic": ["gap_ahead", "in_traffic", "position"],
        "Tyre only (age, compound, fresh, stint)": [f for f in DEG_FEATURES if f not in
                                                    ("tyre_life", "stint_lap", "compound_hardness",
                                                     "fresh_tyre", "stint_number")],
    }
    base = models.make_regressors(DEG_FEATURES, params)["XGBoost"]
    old = deg[deg["Season"].isin(config.OLD_ERA)].reset_index(drop=True)
    folds, _ = group_kfold(old)
    tr, te = era_split(deg)
    rows = []
    for name, drop in groups.items():
        feats = [f for f in DEG_FEATURES if f not in drop]
        maes = []
        for a, b in folds:
            _, p = _fit_predict(base, old.iloc[a], old.iloc[b], features=feats)
            maes.append(np.mean(np.abs(old["deg_delta"].iloc[b] - p)))
        _, p = _fit_predict(base, deg.iloc[tr], deg.iloc[te], features=feats)
        m2 = regression_metrics(deg["deg_delta"].iloc[te], p)
        rows.append({"feature_set": name, "n_features": len(feats), "E1_MAE": np.mean(maes),
                     "E2_MAE": m2["MAE"], "E2_R2": m2["R2"]})
    return _save(pd.DataFrame(rows), "ablation")
