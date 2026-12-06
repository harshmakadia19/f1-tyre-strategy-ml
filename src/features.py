"""Feature engineering and target construction (plan Sections 6.2-6.4).

Key formulas
------------
Fuel correction (a car gets lighter, and so faster, as it burns fuel)::

    k      = 0.03 s/kg * race_fuel_kg / race_laps     (s per lap of fuel)
    t_corr = t_lap - k * laps_remaining

Degradation target (removes the speed of the car and the track, so laps from
different races can be pooled)::

    deg_delta = t_corr - median(t_corr of the first 3 clean laps of the stint)

Pit-stop target::

    pit_within_2 = 1  if the driver enters the pit lane on this lap or the next
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .cleaning import is_green

# ---------------------------------------------------------------------------
# Feature lists
# ---------------------------------------------------------------------------
DEG_FEATURES = [
    "tyre_life", "stint_lap", "compound_hardness", "fresh_tyre", "stint_number",
    "track_temp", "air_temp", "humidity", "race_progress", "laps_remaining",
    "lap_time_ref", "total_laps", "gap_ahead", "in_traffic", "position", "era_2026",
    "field_slope",
]
PIT_FEATURES = [
    "tyre_life", "stint_lap", "compound_hardness", "fresh_tyre", "stint_number",
    "race_progress", "laps_remaining", "total_laps", "position_prev",
    "gap_ahead_prev", "gap_behind_prev", "recent_deg_slope", "pace_vs_stint_best",
    "used_two_compounds", "under_sc_or_vsc", "sc_prev_lap", "pits_prev_lap_field",
    "track_temp", "era_2026", "field_slope", "field_pitted_share", "pits_last3_field",
]


def fuel_penalty_per_lap(df: pd.DataFrame, s_per_kg: float = config.FUEL_PENALTY_S_PER_KG) -> pd.Series:
    """Seconds of lap time per lap of fuel still on board, per race."""
    kg = df["Season"].map(config.RACE_FUEL_KG).fillna(110)
    return s_per_kg * kg / df["TotalLaps"]


def add_race_context(df: pd.DataFrame, fuel_s_per_kg: float = config.FUEL_PENALTY_S_PER_KG) -> pd.DataFrame:
    """Columns that are shared by both tasks. ``df`` = all laps of dry races."""
    df = df.sort_values(["RaceId", "Driver", "LapNumber"]).copy()
    df["laps_remaining"] = (df["TotalLaps"] - df["LapNumber"]).clip(lower=0)
    df["race_progress"] = df["LapNumber"] / df["TotalLaps"]
    df["fuel_penalty"] = fuel_penalty_per_lap(df, fuel_s_per_kg)
    df["lap_time_corr"] = df["LapTime"] - df["fuel_penalty"] * df["laps_remaining"]
    df["compound_hardness"] = df["Compound"].map(config.COMPOUND_HARDNESS)
    df["fresh_tyre"] = df["FreshTyre"].astype(int)
    df["tyre_life"] = df["TyreLife"]
    df["stint_number"] = df["Stint"]
    df["stint_lap"] = df.groupby(["RaceId", "Driver", "Stint"]).cumcount() + 1
    df["track_temp"] = df["TrackTemp"]
    df["air_temp"] = df["AirTemp"]
    df["humidity"] = df["Humidity"]
    df["position"] = df["Position"]
    df["total_laps"] = df["TotalLaps"]
    df["era_2026"] = (df["Season"] >= 2026).astype(int)
    df["green"] = is_green(df["TrackStatus"])
    st = df["TrackStatus"].fillna("").astype(str)
    df["under_sc_or_vsc"] = st.str.contains("4|6|7").astype(int)

    # Gap to the car ahead / behind on the road, from the time each car
    # crossed the line at the end of the lap ("dirty air" proxy).
    order = df.sort_values(["RaceId", "LapNumber", "Time"])
    gap_ahead = order.groupby(["RaceId", "LapNumber"])["Time"].diff()
    gap_behind = -order.groupby(["RaceId", "LapNumber"])["Time"].diff(-1)
    df["gap_ahead"] = gap_ahead.reindex(df.index).clip(0, 10).fillna(10)
    df["gap_behind"] = gap_behind.reindex(df.index).clip(0, 10).fillna(10)
    df["in_traffic"] = (df["gap_ahead"] < config.TRAFFIC_GAP_S).astype(int)

    # Reference lap time of the circuit (20th percentile of green dry laps):
    # a proxy for track length / speed that is available for unseen circuits.
    ok = df["green"] & df["Compound"].isin(config.DRY_COMPOUNDS) & df["LapTime"].notna()
    ref = df[ok].groupby("RaceId")["LapTime"].quantile(0.2)
    df["lap_time_ref"] = df["RaceId"].map(ref)
    return df


def _cum_slope(a: pd.DataFrame, keys: list, min_n: int) -> pd.Series:
    """Least-squares slope of y on x using all laps *before* each lap number.

    slope = cov(x, y) / var(x), computed from running sums so it only uses
    information that was available to the pit wall at that moment.
    """
    g = a.groupby(keys + ["LapNumber"])[["n", "sx", "sy", "sxy", "sxx"]].sum().sort_index()
    lvl = list(range(len(keys)))
    c = g.groupby(level=lvl).cumsum().groupby(level=lvl).shift(1).fillna(0)
    n = c["n"]
    mx, my = c["sx"] / n, c["sy"] / n
    var = c["sxx"] / n - mx ** 2
    slope = ((c["sxy"] / n - mx * my) / var).where((n >= min_n) & (var > 1))
    return slope


def field_degradation_slope(deg: pd.DataFrame, min_n: int = config.FIELD_SLOPE_MIN_LAPS) -> pd.Series:
    """Race-so-far degradation rate (s/lap) of the whole field on this compound.

    For a lap L of race R on compound c, take every clean lap of every
    driver on compound c that was completed *before* lap L and fit
    deg_delta = a + b * stint_lap. The slope b tells the model how hard this
    race is on that compound today (track surface, compound allocation,
    weather), which pre-race features cannot see. If fewer than ``min_n``
    laps exist yet, the slope over all compounds is used; at the very start
    of a race the value is missing (XGBoost / RF handle it, linear models
    get the training median).
    """
    x = deg["stint_lap"].astype(float)
    y = deg["deg_delta"]
    a = pd.DataFrame({"RaceId": deg["RaceId"], "Compound": deg["Compound"],
                      "LapNumber": deg["LapNumber"], "n": 1, "sx": x, "sy": y,
                      "sxy": x * y, "sxx": x * x})
    by_comp = _cum_slope(a, ["RaceId", "Compound"], min_n)
    by_race = _cum_slope(a, ["RaceId"], min_n)
    s1 = pd.MultiIndex.from_frame(deg[["RaceId", "Compound", "LapNumber"]]).map(by_comp.to_dict())
    s2 = pd.MultiIndex.from_frame(deg[["RaceId", "LapNumber"]]).map(by_race.to_dict())
    out = pd.Series(np.asarray(s1, dtype=float), index=deg.index)
    out = out.fillna(pd.Series(np.asarray(s2, dtype=float), index=deg.index))
    return out.clip(-0.3, 0.4)


def build_degradation_table(clean: pd.DataFrame) -> pd.DataFrame:
    """Add the regression target ``deg_delta`` to cleaned laps."""
    df = clean.sort_values(["RaceId", "Driver", "Stint", "LapNumber"]).copy()
    g = df.groupby(["RaceId", "Driver", "Stint"])["lap_time_corr"]
    first_k = g.transform(lambda s: s.iloc[:config.BASELINE_LAPS].median())
    df["deg_delta"] = df["lap_time_corr"] - first_k
    df["stint_clean_idx"] = df.groupby(["RaceId", "Driver", "Stint"]).cumcount() + 1
    df["field_slope"] = field_degradation_slope(df)
    return df


def _rolling_slope(y: pd.Series, x: pd.Series, window: int = 5) -> pd.Series:
    """Least-squares slope of y on x over a trailing window (NaNs ignored)."""
    xy = (x * y)
    mx = x.where(y.notna()).rolling(window, min_periods=3).mean()
    my = y.rolling(window, min_periods=3).mean()
    mxy = xy.rolling(window, min_periods=3).mean()
    mxx = (x.where(y.notna()) ** 2).rolling(window, min_periods=3).mean()
    var = mxx - mx ** 2
    return ((mxy - mx * my) / var.replace(0, np.nan))


def build_pit_table(ctx: pd.DataFrame, deg: pd.DataFrame | None = None) -> pd.DataFrame:
    """Lap-level table for pit-stop classification.

    Every feature that depends on how the current lap went is taken from the
    *previous* lap (``shift(1)``), because the decision to pit is made before
    the lap is finished. Using the current lap time would leak the slow pit
    entry into the features.
    """
    df = ctx[ctx["Compound"].isin(config.DRY_COMPOUNDS)].copy()
    df = df.sort_values(["RaceId", "Driver", "LapNumber"])
    key = ["RaceId", "Driver"]
    df["pit_in"] = df["PitInTime"].notna().astype(int)

    # A pit entry on the driver's final recorded lap is a retirement, not a stop.
    last_lap = df.groupby(key)["LapNumber"].transform("max")
    df.loc[(df["LapNumber"] == last_lap), "pit_in"] = 0
    # Under a red flag every car enters the pit lane: not a strategic stop.
    red_flag = df["TrackStatus"].fillna("").astype(str).str.contains("5", regex=False)
    df.loc[red_flag, "pit_in"] = 0

    nxt = df.groupby(key)["pit_in"].shift(-1).fillna(0)
    df["pit_within_2"] = ((df["pit_in"] == 1) | (nxt == 1)).astype(int)

    # Causal pace features computed on green, non-pit laps of the current stint.
    y = df["lap_time_corr"].where(df["green"] & df["PitInTime"].isna() & df["PitOutTime"].isna())
    df["_y"] = y
    gs = df.groupby(["RaceId", "Driver", "Stint"])
    df["_y_prev"] = gs["_y"].shift(1)
    df["recent_deg_slope"] = (
        df.groupby(["RaceId", "Driver", "Stint"], group_keys=False)
          .apply(lambda g: _rolling_slope(g["_y_prev"], g["LapNumber"].astype(float)), include_groups=False)
    ).clip(-2, 2)
    best = gs["_y_prev"].cummin()
    df["pace_vs_stint_best"] = (df["_y_prev"] - best).clip(0, 5)
    df["recent_deg_slope"] = df["recent_deg_slope"].fillna(0)
    df["pace_vs_stint_best"] = df["pace_vs_stint_best"].fillna(0)

    gd = df.groupby(key)
    df["position_prev"] = gd["Position"].shift(1)
    df["gap_ahead_prev"] = gd["gap_ahead"].shift(1).fillna(10)
    df["gap_behind_prev"] = gd["gap_behind"].shift(1).fillna(10)
    df["sc_prev_lap"] = gd["under_sc_or_vsc"].shift(1).fillna(0)
    # Has the driver already used two different dry compounds (a rule in dry races)?
    df["_c"] = df["compound_hardness"]
    n_comp = gd["_c"].transform(lambda s: pd.Series(pd.factorize(s)[0], index=s.index).cummax() + 1)
    df["used_two_compounds"] = (n_comp >= 2).astype(int)
    # How many cars pitted on the previous lap (teams react to rivals' stops).
    pits_per_lap = df.groupby(["RaceId", "LapNumber"])["pit_in"].sum()
    prev = pits_per_lap.groupby(level=0).shift(1).fillna(0)
    df["pits_prev_lap_field"] = pd.MultiIndex.from_arrays(
        [df["RaceId"], df["LapNumber"]]).map(prev.to_dict()).fillna(0).astype(float)

    # Share of the field that has already stopped, and stops in the last 3 laps.
    df["_stopped"] = (df["Stint"] > 1).astype(int)
    lap_share = df.groupby(["RaceId", "LapNumber"])["_stopped"].mean()
    lap_share = lap_share.groupby(level=0).shift(1).fillna(0)
    df["field_pitted_share"] = pd.MultiIndex.from_arrays(
        [df["RaceId"], df["LapNumber"]]).map(lap_share.to_dict()).fillna(0).astype(float)
    last3 = pits_per_lap.groupby(level=0).transform(lambda s: s.shift(1).rolling(3, min_periods=1).sum()).fillna(0)
    df["pits_last3_field"] = pd.MultiIndex.from_arrays(
        [df["RaceId"], df["LapNumber"]]).map(last3.to_dict()).fillna(0).astype(float)
    # Race-so-far degradation of the field on this compound (from the clean laps).
    if deg is not None:
        fs = deg.groupby(["RaceId", "Compound", "LapNumber"])["field_slope"].first()
        # carry the last known value forward to laps without a clean lap
        full = df[["RaceId", "Compound", "LapNumber"]].drop_duplicates().set_index(
            ["RaceId", "Compound", "LapNumber"]).sort_index()
        full["fs"] = fs.reindex(full.index)
        full["fs"] = full.groupby(level=[0, 1])["fs"].ffill()
        df["field_slope"] = pd.MultiIndex.from_frame(df[["RaceId", "Compound", "LapNumber"]]).map(
            full["fs"].to_dict()).astype(float)
    else:
        df["field_slope"] = np.nan

    # Rows we cannot or should not predict on.
    keep = (
        (df["LapNumber"] > 1)
        & ~red_flag                                     # red flag: every car enters the pit lane
        & df["PitOutTime"].isna()                       # just left the pits
        & (df["LapNumber"] < df["TotalLaps"] - 1)       # last laps: nobody stops
        & df["TyreLife"].notna()
        & df["position_prev"].notna()
    )
    df = df[keep].drop(columns=["_y", "_y_prev", "_c", "_stopped"])
    return df


def build_all(raw: pd.DataFrame, fuel_s_per_kg: float = config.FUEL_PENALTY_S_PER_KG):
    """Run cleaning + features. Returns (deg_table, pit_table, removal_log)."""
    from .cleaning import clean_laps, drop_wet_races
    ctx = add_race_context(drop_wet_races(raw), fuel_s_per_kg)
    # Cleaning runs on the raw table so the log includes the wet-race rule.
    clean, log = clean_laps(raw)
    deg = build_degradation_table(ctx.loc[ctx.index.intersection(clean.index)])
    pit = build_pit_table(ctx, deg)
    return deg, pit, log
