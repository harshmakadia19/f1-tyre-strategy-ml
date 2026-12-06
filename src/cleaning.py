"""Cleaning rules (plan Section 6.1) with a removal log.

Race lap times contain many laps that say nothing about tyre wear: the
standing start, laps behind the safety car, the slow laps into and out of
the pit lane, rain laps. Each rule below removes one of these, and
``clean_laps`` records how many laps every rule removed so the report can
show a removal table.
"""
from __future__ import annotations

import pandas as pd

from . import config

NON_GREEN_CODES = ("2", "4", "5", "6", "7")  # yellow, SC, red, VSC, VSC ending


def is_green(track_status: pd.Series) -> pd.Series:
    """True when no yellow/SC/VSC/red code appears during the lap."""
    s = track_status.fillna("").astype(str)
    mask = pd.Series(True, index=s.index)
    for code in NON_GREEN_CODES:
        mask &= ~s.str.contains(code, regex=False)
    return mask


def wet_races(df: pd.DataFrame) -> pd.Index:
    """Races where more than WET_RACE_THRESHOLD of laps used INTER/WET tyres."""
    share = df["Compound"].isin(["INTERMEDIATE", "WET"]).groupby(df["RaceId"]).mean()
    return share[share > config.WET_RACE_THRESHOLD].index


def drop_wet_races(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df["RaceId"].isin(wet_races(df))].copy()


def clean_laps(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply every cleaning rule in order.

    Returns
    -------
    clean : DataFrame of laps suitable for degradation modelling
    log   : DataFrame with one row per rule and the laps removed per season
    """
    log = []
    cur = df.copy()

    def step(name: str, keep: pd.Series):
        nonlocal cur
        removed = cur.loc[~keep, "Season"].value_counts()
        row = {"rule": name, "removed_total": int((~keep).sum())}
        row.update({str(s): int(removed.get(s, 0)) for s in config.SEASONS})
        log.append(row)
        cur = cur.loc[keep].copy()

    start = {"rule": "Raw laps", "removed_total": 0}
    start.update({str(s): int((cur["Season"] == s).sum()) for s in config.SEASONS})

    step("1. Wet races (>5% laps on intermediate/wet)", ~cur["RaceId"].isin(wet_races(cur)))
    step("2. Non-dry compound or rain during lap",
         cur["Compound"].isin(config.DRY_COMPOUNDS) & ~cur["Rainfall"])
    step("3. Lap 1 (standing start)", cur["LapNumber"] > 1)
    step("4. Pit-in and pit-out laps", cur["PitInTime"].isna() & cur["PitOutTime"].isna())
    step("5. Yellow flag / SC / VSC / red flag", is_green(cur["TrackStatus"]))
    step("6. Missing lap time or tyre data",
         cur["LapTime"].notna() & cur["TyreLife"].notna() & cur["Stint"].notna())
    step("7. Inaccurate, deleted or interpolated laps",
         cur["IsAccurate"] & ~cur["Deleted"] & ~cur["FastF1Generated"])
    med = cur.groupby(["RaceId", "Driver", "Stint"])["LapTime"].transform("median")
    step(f"8. Slower than {int(config.OUTLIER_FACTOR*100)}% of stint median",
         cur["LapTime"] <= config.OUTLIER_FACTOR * med)
    n = cur.groupby(["RaceId", "Driver", "Stint"])["LapTime"].transform("size")
    step(f"9. Stints with < {config.MIN_STINT_CLEAN_LAPS} clean laps",
         n >= config.MIN_STINT_CLEAN_LAPS)

    log_df = pd.DataFrame([start] + log)
    final = {"rule": "Clean laps kept", "removed_total": len(cur)}
    final.update({str(s): int((cur["Season"] == s).sum()) for s in config.SEASONS})
    log_df = pd.concat([log_df, pd.DataFrame([final])], ignore_index=True)
    return cur, log_df
