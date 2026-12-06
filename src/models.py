"""Model factories and hyper-parameter search spaces (plan Section 8).

Degradation (regression):  Mean baseline, Ridge, Random Forest, XGBoost
Pit stops (classification): Logistic Regression, Random Forest, XGBoost
"""
from __future__ import annotations

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from . import config

RS = config.RANDOM_STATE


def _linear_preprocessor(features):
    """Scale numeric features; one-hot encode the compound for linear models.

    For a linear model the ordinal code SOFT=0, MEDIUM=1, HARD=2 would force
    the MEDIUM effect to sit exactly half-way between SOFT and HARD, so we
    one-hot encode it instead. Trees can split anywhere and keep the code.
    Missing values (the race-so-far slope at the start of a race) are filled
    with the training median; trees handle them natively.
    """
    cat = [f for f in features if f == "compound_hardness"]
    num = [f for f in features if f not in cat]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat),
    ])


# ---------------------------------------------------------------------------
# Task A: degradation regression
# ---------------------------------------------------------------------------
def make_regressors(features, params=None):
    params = params or {}
    return {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Ridge": Pipeline([("prep", _linear_preprocessor(features)),
                           ("model", Ridge(**params.get("Ridge", {"alpha": 1.0})))]),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, n_jobs=-1, random_state=RS,
            **params.get("Random Forest", {"max_depth": 14, "min_samples_leaf": 20,
                                            "max_features": 0.5})),
        "XGBoost": XGBRegressor(
            tree_method="hist", n_jobs=4, random_state=RS, objective="reg:absoluteerror",
            **params.get("XGBoost", {"n_estimators": 500, "learning_rate": 0.05,
                                      "max_depth": 6, "subsample": 0.8,
                                      "colsample_bytree": 0.8, "min_child_weight": 20})),
    }


REG_SEARCH_SPACES = {
    "Ridge": {"model__alpha": loguniform(1e-3, 1e3)},
    "Random Forest": {"max_depth": randint(6, 20), "min_samples_leaf": randint(5, 80),
                      "max_features": uniform(0.3, 0.6)},
    "XGBoost": {"n_estimators": randint(200, 900), "learning_rate": loguniform(0.02, 0.2),
                "max_depth": randint(3, 9), "subsample": uniform(0.6, 0.4),
                "colsample_bytree": uniform(0.5, 0.5), "min_child_weight": randint(5, 80)},
}


# ---------------------------------------------------------------------------
# Task B: pit-stop classification
# ---------------------------------------------------------------------------
def make_classifiers(features, pos_weight: float, params=None):
    """``pos_weight`` = (#negatives / #positives) in the training fold."""
    params = params or {}
    xgb_base = dict(tree_method="hist", n_jobs=4, random_state=RS, eval_metric="aucpr",
                    **params.get("XGBoost", {"n_estimators": 400, "learning_rate": 0.05,
                                              "max_depth": 5, "subsample": 0.8,
                                              "colsample_bytree": 0.8, "min_child_weight": 10}))
    rf_params = params.get("Random Forest", {"max_depth": 14, "min_samples_leaf": 10,
                                             "max_features": 0.5})
    return {
        "Logistic Regression + weights": Pipeline([
            ("prep", _linear_preprocessor(features)),
            ("model", LogisticRegression(class_weight="balanced", max_iter=2000,
                                         C=params.get("Logistic Regression", {}).get("C", 1.0)))]),
        "Random Forest + weights": RandomForestClassifier(
            n_estimators=300, n_jobs=-1, random_state=RS, class_weight="balanced_subsample", **rf_params),
        "XGBoost (no handling)": XGBClassifier(**xgb_base),
        "XGBoost + weights": XGBClassifier(scale_pos_weight=pos_weight, **xgb_base),
        "XGBoost + SMOTE": "smote",          # built in experiments (needs imblearn pipeline)
        "XGBoost + tuned threshold": "threshold",
    }


def make_smote_xgb(params=None):
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    params = params or {}
    return ImbPipeline([
        ("impute", SimpleImputer(strategy="median")),   # SMOTE cannot handle missing values
        ("smote", SMOTE(random_state=RS, sampling_strategy=0.5)),
        ("model", XGBClassifier(tree_method="hist", n_jobs=4, random_state=RS, eval_metric="aucpr",
                                **params.get("XGBoost", {"n_estimators": 400, "learning_rate": 0.05,
                                                          "max_depth": 5, "subsample": 0.8,
                                                          "colsample_bytree": 0.8,
                                                          "min_child_weight": 10}))),
    ])


CLF_SEARCH_SPACES = {
    "XGBoost": {"n_estimators": randint(200, 800), "learning_rate": loguniform(0.02, 0.2),
                "max_depth": randint(3, 8), "subsample": uniform(0.6, 0.4),
                "colsample_bytree": uniform(0.5, 0.5), "min_child_weight": randint(1, 50)},
}
