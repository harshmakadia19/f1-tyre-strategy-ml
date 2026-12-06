"""Download race laps for 2022-2026 and save one parquet file per race.

Two interchangeable back ends produce the same table:

* ``tracinginsights`` (default): the TracingInsights GitHub archive, which
  stores the output of FastF1 for every session as JSON. It needs no F1
  account and downloads a season in about a minute.
* ``fastf1``: calls the FastF1 library directly (``session.load``). This is
  the original source of the data; use it if you prefer the official API.

Every row of the output is one lap by one driver. Column names follow
FastF1 (``LapTime``, ``TyreLife``, ``Compound`` ...) so the rest of the code
does not care which back end was used.
"""
from __future__ import annotations

import json
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from . import config

# Grand Prix names, used to discover which races exist in each season.
CANDIDATE_EVENTS = [
    "Bahrain", "Saudi Arabian", "Australian", "Japanese", "Chinese", "Miami",
    "Emilia Romagna", "Monaco", "Canadian", "Spanish", "Barcelona-Catalunya",
    "Austrian", "British", "Belgian", "Hungarian", "Dutch", "Italian",
    "Madrid", "Azerbaijan", "Singapore", "United States", "Mexico City",
    "São Paulo", "Las Vegas", "Qatar", "Abu Dhabi", "French",
]
CANDIDATE_EVENTS = [f"{e} Grand Prix" for e in CANDIDATE_EVENTS]

# Map TracingInsights short field names to FastF1 column names.
TI_RENAME = {
    "time": "LapTime", "lap": "LapNumber", "compound": "Compound", "stint": "Stint",
    "life": "TyreLife", "fresh": "FreshTyre", "pos": "Position", "status": "TrackStatus",
    "drv": "Driver", "team": "Team", "pin": "PitInTime", "pout": "PitOutTime",
    "sesT": "Time", "lST": "LapStartTime", "iacc": "IsAccurate", "del": "Deleted",
    "ff1G": "FastF1Generated", "s1": "Sector1Time", "s2": "Sector2Time", "s3": "Sector3Time",
    "vst": "SpeedST", "wAT": "AirTemp", "wTT": "TrackTemp", "wH": "Humidity",
    "wR": "Rainfall", "wWS": "WindSpeed", "wP": "Pressure",
}
STANDARD_COLUMNS = list(TI_RENAME.values()) + [
    "Season", "Round", "EventName", "Circuit", "TotalLaps", "EventDate"]


# ----------------------------------------------------------------------------
# TracingInsights back end
# ----------------------------------------------------------------------------
def _ti_url(season: int, event: str, file: str) -> str:
    return config.TRACINGINSIGHTS_URL.format(
        season=season, event=urllib.parse.quote(event), file=file)


def _get(url: str, retries: int = 3):
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    return None


def discover_events(season: int) -> list[str]:
    """Return the Grand Prix names that have race lap data for ``season``."""
    def exists(event):
        r = requests.head(_ti_url(season, event, "session_laptimes.json"), timeout=30)
        return event if r.status_code == 200 else None
    with ThreadPoolExecutor(8) as ex:
        found = [e for e in ex.map(exists, CANDIDATE_EVENTS) if e]
    return found


def _none_to_nan(values):
    return [np.nan if v in ("None", None, "") else v for v in values]


def load_race_tracinginsights(season: int, event: str) -> pd.DataFrame | None:
    r = _get(_ti_url(season, event, "session_laptimes.json"))
    if r is None:
        return None
    raw = json.loads(r.content)
    df = pd.DataFrame({k: _none_to_nan(v) for k, v in raw.items() if k in TI_RENAME})
    df = df.rename(columns=TI_RENAME)

    info_r = _get(_ti_url(season, event, "session_info.json"))
    info = json.loads(info_r.content) if info_r is not None else {}
    meeting = info.get("session_info", {}).get("Meeting", {})
    df["Round"] = meeting.get("Number", np.nan)
    df["Circuit"] = meeting.get("Circuit", {}).get("ShortName", event.replace(" Grand Prix", ""))
    df["TotalLaps"] = info.get("total_laps", np.nan)
    start = info.get("session_info", {}).get("StartDate")
    if start is None and "lSD" in raw:
        start = next((d for d in raw["lSD"] if d not in ("None", None)), None)
    df["EventDate"] = pd.to_datetime(start).normalize() if start else pd.NaT
    df["Season"] = season
    df["EventName"] = event
    return df


# ----------------------------------------------------------------------------
# FastF1 back end
# ----------------------------------------------------------------------------
def load_race_fastf1(season: int, rnd: int) -> pd.DataFrame | None:
    import fastf1  # imported lazily so the other back end does not need it
    config.FASTF1_CACHE.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(config.FASTF1_CACHE))
    session = fastf1.get_session(season, rnd, "R")
    session.load(laps=True, telemetry=False, weather=True, messages=False)
    laps = session.laps.copy()
    weather = laps.get_weather_data().reset_index(drop=True)
    laps = laps.reset_index(drop=True)
    for col in ["AirTemp", "TrackTemp", "Humidity", "Rainfall", "WindSpeed", "Pressure"]:
        laps[col] = weather[col].values
    for col in ["LapTime", "Sector1Time", "Sector2Time", "Sector3Time",
                "PitInTime", "PitOutTime", "Time", "LapStartTime"]:
        laps[col] = laps[col].dt.total_seconds()
    laps["FastF1Generated"] = laps.get("FastF1Generated", False)
    laps["Season"] = season
    laps["Round"] = rnd
    laps["EventName"] = session.event["EventName"]
    laps["Circuit"] = session.event["Location"]
    laps["TotalLaps"] = session.total_laps
    laps["EventDate"] = pd.Timestamp(session.event["EventDate"]).normalize()
    return laps[[c for c in STANDARD_COLUMNS if c in laps.columns]]


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------
def _standardise(df: pd.DataFrame) -> pd.DataFrame:
    num = ["LapTime", "LapNumber", "Stint", "TyreLife", "Position", "PitInTime",
           "PitOutTime", "Time", "LapStartTime", "Sector1Time", "Sector2Time",
           "Sector3Time", "SpeedST", "AirTemp", "TrackTemp", "Humidity",
           "WindSpeed", "Pressure", "Round", "TotalLaps"]
    for c in num:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["FreshTyre", "IsAccurate", "Deleted", "Rainfall", "FastF1Generated"]:
        if c in df:
            df[c] = df[c].map({True: True, False: False, "True": True,
                               "False": False}).fillna(False).astype(bool)
    df["TrackStatus"] = df["TrackStatus"].astype(str).replace("nan", "")
    df["Compound"] = df["Compound"].astype(str).str.upper()
    return df


def download_season(season: int, overwrite: bool = False, verbose: bool = True) -> list:
    """Download every race of ``season`` into ``data/raw/<season>_<event>.parquet``."""
    events = discover_events(season)
    saved = []
    for event in events:
        out = config.RAW_DIR / f"{season}_{event.replace(' ', '_')}.parquet"
        if out.exists() and not overwrite:
            saved.append(out)
            continue
        df = load_race_tracinginsights(season, event)
        if df is None or df.empty:
            continue
        df = _standardise(df)
        df.to_parquet(out, index=False)
        saved.append(out)
        if verbose:
            print(f"  {season} {event:<28} {len(df):>5} laps -> {out.name}")
    return saved


def download_all(seasons=None, overwrite: bool = False) -> None:
    for season in seasons or config.SEASONS:
        print(f"Season {season}")
        download_season(season, overwrite=overwrite)


def load_raw() -> pd.DataFrame:
    """Read every race parquet into one DataFrame and assign round order."""
    files = sorted(config.RAW_DIR.glob("*.parquet"))
    if not files:
        raise FileNotFoundError("No raw data. Run `python -m scripts.download_data` first.")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    # Round number = order of the race date within the season (robust even
    # when session_info.json is missing for some events).
    order = (df.groupby(["Season", "EventName"])["EventDate"].first()
               .reset_index().sort_values(["Season", "EventDate"]))
    order["RoundOrder"] = order.groupby("Season").cumcount() + 1
    df = df.merge(order[["Season", "EventName", "RoundOrder"]], on=["Season", "EventName"])
    df["RaceId"] = df["Season"].astype(str) + "_" + df["RoundOrder"].astype(str).str.zfill(2)
    df["TotalLaps"] = df["TotalLaps"].fillna(df.groupby("RaceId")["LapNumber"].transform("max"))
    return df


if __name__ == "__main__":
    download_all()
