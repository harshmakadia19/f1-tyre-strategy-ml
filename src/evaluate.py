"""Metrics (plan Section 9).

Regression
    MAE  = (1/n) * sum |y - y_hat|                (seconds, main metric)
    RMSE = sqrt((1/n) * sum (y - y_hat)^2)         (punishes big misses)
    R^2  = 1 - sum (y - y_hat)^2 / sum (y - y_bar)^2

Classification (positive class = "pits within 2 laps")
    precision = TP / (TP + FP)    recall = TP / (TP + FN)
    F1        = 2 * precision * recall / (precision + recall)
    PR-AUC    = area under the precision-recall curve (average precision)
    ROC-AUC   = probability a random positive is ranked above a random negative
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_recall_curve,
                             precision_score, r2_score, recall_score, roc_auc_score)


def regression_metrics(y, pred) -> dict:
    return {"MAE": mean_absolute_error(y, pred),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "R2": r2_score(y, pred), "n": len(y)}


def best_f1_threshold(y, proba) -> float:
    """Threshold that maximises F1 on a validation set."""
    p, r, t = precision_recall_curve(y, proba)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[np.nanargmax(f1[:-1])]) if len(t) else 0.5


def classification_metrics(y, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {"PR-AUC": average_precision_score(y, proba), "ROC-AUC": roc_auc_score(y, proba),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "Accuracy": float((pred == y).mean()), "threshold": threshold}


def stop_hit_rate(df: pd.DataFrame, proba, threshold: float) -> dict:
    """Event-level score: share of real pit stops that got an alarm in the
    2 laps before (or on) the pit lap, and false alarms per race."""
    d = df[["RaceId", "Driver", "LapNumber", "pit_in", "pit_within_2"]].copy()
    d["alarm"] = (proba >= threshold).astype(int)
    d = d.sort_values(["RaceId", "Driver", "LapNumber"])
    g = d.groupby(["RaceId", "Driver"])["alarm"]
    d["alarm_prev"] = g.shift(1).fillna(0)
    stops = d[d["pit_in"] == 1]
    hit = ((stops["alarm"] == 1) | (stops["alarm_prev"] == 1)).mean()
    false_alarms = ((d["alarm"] == 1) & (d["pit_within_2"] == 0)).groupby(d["RaceId"]).sum().mean()
    return {"stops_caught": float(hit), "false_alarms_per_race": float(false_alarms)}


def error_by_bucket(df: pd.DataFrame, y_col: str, pred_col: str, by: str, bins=None) -> pd.DataFrame:
    d = df[[by, y_col, pred_col]].copy()
    if bins is not None:
        d[by] = pd.cut(d[by], bins=bins)
    d["abs_err"] = (d[y_col] - d[pred_col]).abs()
    return d.groupby(by, observed=True)["abs_err"].agg(["mean", "count"]).rename(
        columns={"mean": "MAE", "count": "n"}).reset_index()
