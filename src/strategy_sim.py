"""Task C: a transparent race-strategy simulator for the 2027 what-if.

Race time of a strategy with stints (c_1, L_1), ..., (c_K, L_K):

    T = sum_k [ L_k * offset(c_k) + m * sum_{a=1..L_k} deg(c_k, a, s_k, k) ]
        + (K - 1) * pit_loss

* ``offset(c)``  - how much slower a fresh compound c is than a fresh HARD,
                   estimated from 2026 laps (same driver, same race).
* ``deg(...)``   - degradation predicted by the Task A model for tyre age a,
                   in stint k, starting on race lap s_k.
* ``m``          - degradation multiplier: 1.0 = 2026, 1.1-1.3 = 2027 scenarios.
* ``pit_loss``   - time lost driving through the pit lane, measured per circuit.

The base lap time and fuel effect are the same for every strategy, so they
cancel when strategies are compared and are left out.

Legal strategies: at least one stop, at least two different dry compounds,
each stint between MIN_STINT_LAPS and the longest stint seen for that
compound (shortened by 1/m when tyres wear faster).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import config
from .cleaning import is_green

COMPOUNDS = config.DRY_COMPOUNDS


# ---------------------------------------------------------------------------
# Circuit parameters estimated from data
# ---------------------------------------------------------------------------
def estimate_pit_loss(ctx: pd.DataFrame) -> pd.Series:
    """Pit loss per race = in-lap + out-lap - 2 x the driver's median green lap.

    Only stops where both laps were green are used, so safety-car stops do
    not make the pit lane look cheap.
    """
    d = ctx.sort_values(["RaceId", "Driver", "LapNumber"])
    med = d[d["green"] & d["PitInTime"].isna() & d["PitOutTime"].isna()].groupby(
        ["RaceId", "Driver"])["LapTime"].median().rename("med")
    d = d.join(med, on=["RaceId", "Driver"])
    d["next_time"] = d.groupby(["RaceId", "Driver"])["LapTime"].shift(-1)
    d["next_out"] = d.groupby(["RaceId", "Driver"])["PitOutTime"].shift(-1)
    d["next_green"] = d.groupby(["RaceId", "Driver"])["green"].shift(-1)
    stops = d[d["PitInTime"].notna() & d["next_out"].notna() & d["green"] & (d["next_green"] == True)]
    loss = stops["LapTime"] + stops["next_time"] - 2 * stops["med"]
    loss = loss[(loss > 10) & (loss < 45)]
    return loss.groupby(stops.loc[loss.index, "RaceId"]).median()


def estimate_compound_offsets(deg: pd.DataFrame, season: int = 2026, shrink_n: int = 200):
    """Fresh-tyre pace of SOFT and MEDIUM relative to HARD (seconds per lap).

    Fixed-effects regression on clean laps, separately for each race:

        t_corr = alpha_driver + delta_S*[SOFT] + delta_M*[MEDIUM]
                 + sum_c beta_c * stint_lap * [c] + gamma * lap_number + e

    * alpha_driver removes the speed of each car/driver (we de-mean within driver),
    * beta_c is the linear degradation rate of compound c,
    * gamma absorbs track evolution and any error in the fuel correction,
    * delta_S, delta_M are the offsets we want. They are identified by
      drivers who used more than one compound in the race.

    Per-race estimates are shrunk towards the pooled 2026 estimate:
    offset = (n * race + shrink_n * pooled) / (n + shrink_n), where n is the
    number of laps on the compound in that race.
    """
    d = deg[deg["Season"] == season].copy()

    def fit(g):
        X = pd.DataFrame({
            "S": (g["Compound"] == "SOFT").astype(float),
            "M": (g["Compound"] == "MEDIUM").astype(float),
            "lapS": g["stint_lap"] * (g["Compound"] == "SOFT"),
            "lapM": g["stint_lap"] * (g["Compound"] == "MEDIUM"),
            "lapH": g["stint_lap"] * (g["Compound"] == "HARD"),
            "lap": g["LapNumber"].astype(float)})
        y = g["lap_time_corr"]
        key = g["RaceId"] + "_" + g["Driver"]
        Xd = X - X.groupby(key.values).transform("mean")
        yd = y - y.groupby(key.values).transform("mean")
        keep = [c for c in Xd if Xd[c].abs().sum() > 0]
        coef, *_ = np.linalg.lstsq(Xd[keep].values, yd.values, rcond=None)
        coef = dict(zip(keep, coef))
        return {"SOFT": coef.get("S", np.nan), "MEDIUM": coef.get("M", np.nan),
                "n_SOFT": int(X["S"].sum()), "n_MEDIUM": int(X["M"].sum())}

    pooled = fit(d)
    glob = pd.Series({"SOFT": pooled["SOFT"], "MEDIUM": pooled["MEDIUM"]})
    rows = []
    for race, g in d.groupby("RaceId"):
        r = fit(g)
        for c in ["SOFT", "MEDIUM"]:
            n = r[f"n_{c}"]
            est = r[c] if np.isfinite(r[c]) else glob[c]
            rows.append({"RaceId": race, "Compound": c, "raw_offset": r[c], "n_laps": n,
                         "offset": (n * est + shrink_n * glob[c]) / (n + shrink_n)})
    return pd.DataFrame(rows), glob


def final_field_slopes(deg: pd.DataFrame, season: int = 2026) -> pd.Series:
    """Whole-race degradation slope per (race, compound), used to describe
    each 2026 race to the simulator (the value of ``field_slope`` at the flag)."""
    d = deg[deg["Season"] == season]

    def slope(g):
        return np.polyfit(g["stint_lap"], g["deg_delta"], 1)[0] if len(g) >= 30 else np.nan
    return d.groupby(["RaceId", "Compound"]).apply(slope, include_groups=False).dropna().clip(-0.3, 0.4)


def stint_caps(ctx: pd.DataFrame, season: int = 2026) -> dict:
    """Longest realistic stint per compound (95th percentile of real stints)."""
    d = ctx[(ctx["Season"] == season) & ctx["Compound"].isin(COMPOUNDS)]
    lengths = d.groupby(["RaceId", "Driver", "Stint", "Compound"])["LapNumber"].agg(
        lambda s: s.max() - s.min() + 1).reset_index()
    return lengths.groupby("Compound")["LapNumber"].quantile(config.STINT_LENGTH_QUANTILE).round().to_dict()


def count_stops(ctx: pd.DataFrame) -> pd.Series:
    """Real pit stops per (race, driver).

    A pit entry counts as a stop unless it happened on a red-flag lap (all
    cars enter the pit lane and may change tyres for free) or on the
    driver's last lap (retirement). Counting ``Stint - 1`` instead would
    count red-flag tyre changes as stops.
    """
    d = ctx.sort_values(["RaceId", "Driver", "LapNumber"])
    last = d.groupby(["RaceId", "Driver"])["LapNumber"].transform("max")
    red = d["TrackStatus"].fillna("").astype(str).str.contains("5", regex=False)
    real = d["PitInTime"].notna() & ~red & (d["LapNumber"] < last)
    return real.groupby([d["RaceId"], d["Driver"]]).sum().rename("stops")


def actual_stops(ctx: pd.DataFrame, season: int = 2026) -> pd.DataFrame:
    """Number of stops of the race winner and the median finisher, per race."""
    d = ctx[ctx["Season"] == season]
    last = d.sort_values("LapNumber").groupby(["RaceId", "Driver"]).tail(1)
    finishers = last[last["LapNumber"] >= last["TotalLaps"] - 1]
    stops = count_stops(d)
    finishers = finishers.join(stops.rename("stops"), on=["RaceId", "Driver"])
    winner = finishers[finishers["Position"] == 1].set_index("RaceId")["stops"]
    med = finishers.groupby("RaceId")["stops"].median()
    share1 = finishers.groupby("RaceId")["stops"].apply(lambda s: (s == 1).mean())
    info = d.groupby("RaceId")[["EventName", "Circuit", "RoundOrder"]].first()
    return info.assign(winner_stops=winner, median_stops=med, share_one_stop=share1).reset_index()


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------
class StrategySimulator:
    def __init__(self, model, features, circuit_row: pd.Series, offsets: dict,
                 pit_loss: float, caps: dict, max_stint_number: int = config.MAX_STOPS + 1,
                 field_slopes: dict | None = None):
        self.model, self.features = model, features
        self.c = circuit_row
        self.N = int(circuit_row["total_laps"])
        self.offsets = {"HARD": 0.0, **offsets}
        self.pit_loss = float(pit_loss)
        self.caps = caps
        self.K = max_stint_number
        self.field_slopes = field_slopes or {c: 0.0 for c in COMPOUNDS}
        self._cum = self._precompute()

    def _precompute(self):
        """cum[c, k, s, L] = predicted degradation summed over a stint of
        length L that starts on lap s (1-based) as stint number k."""
        N, K = self.N, self.K
        rows = []
        for ci, comp in enumerate(COMPOUNDS):
            for k in range(1, K + 1):
                for s in range(1, N + 1):
                    ages = np.arange(1, N - s + 2)
                    lap = s + ages - 1
                    rows.append(pd.DataFrame({
                        "ci": ci, "k": k, "s": s, "a": ages,
                        "tyre_life": ages, "stint_lap": ages,
                        "compound_hardness": config.COMPOUND_HARDNESS[comp],
                        "fresh_tyre": 1, "stint_number": k,
                        "track_temp": self.c["track_temp"], "air_temp": self.c["air_temp"],
                        "humidity": self.c["humidity"], "race_progress": lap / N,
                        "laps_remaining": N - lap, "lap_time_ref": self.c["lap_time_ref"],
                        "total_laps": N, "gap_ahead": 2.6, "in_traffic": 0,
                        "position": 10, "era_2026": 1,
                        "field_slope": self.field_slopes[comp]}))
        grid = pd.concat(rows, ignore_index=True)
        grid["pred"] = self.model.predict(grid[self.features])
        cum = np.full((3, K + 1, N + 2, N + 2), np.nan)
        grid = grid.sort_values(["ci", "k", "s", "a"])
        grid["cum"] = grid.groupby(["ci", "k", "s"])["pred"].cumsum()
        cum[grid["ci"].values, grid["k"].values, grid["s"].values, grid["a"].values] = grid["cum"].values
        return cum

    def stint_cost(self, comp, k, s, L, mult):
        ci = COMPOUNDS.index(comp)
        return L * self.offsets[comp] + mult * self._cum[ci, k, s, L]

    def best_strategies(self, mult: float = 1.0, max_stops: int = config.MAX_STOPS,
                        scale_caps: bool = True) -> pd.DataFrame:
        """Fastest legal strategy for each number of stops.

        ``scale_caps``: if True the longest allowed stint shrinks to cap / m
        (tyres that wear faster also last fewer laps). If False only the
        lap-time effect of degradation is scaled (sensitivity check).
        """
        N, mn = self.N, config.MIN_STINT_LAPS
        div = mult if scale_caps else 1.0
        caps = {c: max(mn, int(np.floor(self.caps.get(c, N) / div))) for c in COMPOUNDS}
        results = []
        for stops in range(1, max_stops + 1):
            n_stints = stops + 1
            step = {1: 1, 2: 1, 3: 3}.get(stops, 3)
            best = None
            for seq in itertools.product(COMPOUNDS, repeat=n_stints):
                if len(set(seq)) < 2:
                    continue
                ranges = [range(mn, min(caps[c], N) + 1, step) for c in seq[:-1]]
                for lens in itertools.product(*ranges):
                    last = N - sum(lens)
                    if last < mn or last > caps[seq[-1]]:
                        continue
                    lens_all = list(lens) + [last]
                    s, t = 1, stops * self.pit_loss
                    for k, (c, L) in enumerate(zip(seq, lens_all), start=1):
                        t += self.stint_cost(c, k, s, L, mult)
                        s += L
                    if best is None or t < best[0]:
                        best = (t, seq, lens_all)
            if best is not None:
                results.append({"stops": stops, "time": best[0],
                                "strategy": " - ".join(f"{c[0]}{L}" for c, L in zip(best[1], best[2]))})
        df = pd.DataFrame(results)
        if not df.empty:
            df["gap_to_best"] = df["time"] - df["time"].min()
        return df
