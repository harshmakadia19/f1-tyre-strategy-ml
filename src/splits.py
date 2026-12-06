"""Leakage-safe data splits (plan Section 9).

Laps from the same race share the car, the track, the weather and the
driver, so two laps of one stint are almost copies of each other. A random
80/20 split would put near-copies on both sides and report scores that are
too good. Every split here keeps whole races (or whole circuits, or whole
seasons) together.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from . import config


def group_kfold(df: pd.DataFrame, n_splits: int = config.N_OUTER_FOLDS, group_col: str = "RaceId"):
    """GroupKFold by race, with races shuffled first (deterministic)."""
    races = df[group_col].unique()
    rng = np.random.default_rng(config.RANDOM_STATE)
    perm = {r: i for i, r in enumerate(rng.permutation(races))}
    groups = df[group_col].map(perm).values
    return list(GroupKFold(n_splits=n_splits).split(df, groups=groups)), groups


def era_split(df: pd.DataFrame):
    """E2: train on 2022-2025, test on 2026."""
    train = df["Season"].isin(config.OLD_ERA).values
    test = df["Season"].isin(config.NEW_ERA).values
    return np.where(train)[0], np.where(test)[0]


def adaptation_splits(df: pd.DataFrame, n_values=config.ADAPTATION_N,
                      test_from: int = config.ADAPTATION_TEST_FROM_ROUND_INDEX):
    """E3: old era + first N 2026 races -> fixed test set of later 2026 races.

    The test set (2026 races after round ``test_from``) is the same for every
    N, so the curve shows only the effect of adding new-era data.
    """
    is26 = df["Season"].isin(config.NEW_ERA)
    rounds26 = df.loc[is26, "RoundOrder"]
    test = np.where(is26 & (df["RoundOrder"] > test_from))[0]
    out = {}
    for n in n_values:
        train_mask = df["Season"].isin(config.OLD_ERA) | (is26 & (df["RoundOrder"] <= n))
        only26 = is26 & (df["RoundOrder"] <= n)
        out[n] = {"old_plus_new": np.where(train_mask)[0],
                  "new_only": np.where(only26)[0], "test": test}
    return out


def leave_one_circuit_out(df: pd.DataFrame):
    """E4: hold out every lap ever driven at one circuit."""
    logo = LeaveOneGroupOut()
    groups = df["Circuit"].values
    return list(logo.split(df, groups=groups)), groups
