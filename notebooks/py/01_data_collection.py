# %% [markdown]
# # 01 · Data collection
#
# **Project:** Predicting F1 tyre degradation and pit stops across the 2026 regulation change, and simulating strategy for Pirelli's 2027 tyres.
#
# This notebook explains **where the data comes from**, downloads it, and shows what one row of data looks like.
#
# ## F1 in 60 seconds (for readers who do not follow Formula 1)
#
# * A **Grand Prix** is a race of about 50–78 **laps** (≈ 305 km). Twenty to twenty-two cars start.
# * Every lap is timed to the millisecond. A typical lap takes 70–110 seconds.
# * Cars race on **tyres** made by Pirelli. In dry weather there are three types (**compounds**) at each race: **SOFT** (fastest, wears out quickest), **MEDIUM**, and **HARD** (slowest, lasts longest).
# * As a tyre is used it gets slower. This loss of speed is called **tyre degradation** ("deg").
# * To get fresh tyres a driver makes a **pit stop**: they drive through the pit lane, the crew changes all four tyres (≈ 2–3 s), and they rejoin. The whole detour costs about **20–25 s** compared with staying on track.
# * In a dry race each driver must use **at least two different compounds**, so everybody stops at least once.
# * **Strategy** = how many stops to make, when, and on which compounds. Fewer stops save pit-lane time; more stops give faster, fresher tyres. Degradation decides which is better.
#
# ## The two eras in our data
#
# | | 2022–2025 | 2026 (new rules) | 2027 (announced 5 Dec 2026) |
# |---|---|---|---|
# | Car | ground-effect cars, 798 kg min | 30 kg lighter, 200 mm shorter wheelbase, 30 % less downforce, active wings, ≈50 % electric power | further changes |
# | Tyres | 18-inch Pirelli, C1–C5 (C6 added in 2025) | 25 mm narrower fronts, 30 mm narrower rears, C1–C5 (C6 dropped) | new construction designed for **more** thermal degradation, C6 returns |
# | Race fuel | 110 kg | ≈ 70 kg | – |
# | Strategy | mix of one- and two-stops | mostly one-stops | goal: more multi-stop races |
#
# A model trained on the old cars may not work on the new ones: this is a **distribution shift**, and measuring it is research question RQ1.

# %% [markdown]
# ## Data source
#
# The raw data is official F1 live-timing data as decoded by **FastF1** (Schaefer et al.), an open-source Python library. For every race lap it provides the lap time, sector times, tyre compound, tyre age, stint number, pit-lane entry/exit times, track status (safety car, yellow flags) and the weather at that moment.
#
# We download it through the **TracingInsights** public archive on GitHub, which stores the FastF1 output of every session as JSON (one repository per season). This route needs no F1 account and takes about a minute per season. `src/data_loader.py` also contains a direct FastF1 back end (`load_race_fastf1`) that produces the identical table; set `DATA_BACKEND = "fastf1"` in `src/config.py` to use it.
#
# Only **race** sessions of **2022–2026** are used (practice and qualifying laps are driven with different fuel loads and goals).

# %%
import sys
sys.path.insert(0, "..")
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from src import config
from src.data_loader import download_all, load_raw
from src.viz import set_style, savefig, save_plotly, PLOTLY_TEMPLATE

set_style()
pd.set_option("display.max_columns", 40)

# %%
# Downloads only the races that are not cached yet in data/raw/
download_all()

# %%
raw = load_raw()
print(f"{len(raw):,} laps | {raw['RaceId'].nunique()} races | {raw['Driver'].nunique()} drivers | "
      f"{raw['Circuit'].nunique()} circuits | {raw.shape[1]} columns")

# %% [markdown]
# ### One row = one lap by one driver
#
# The most important raw fields:
#
# | Field | Meaning | Used for |
# |---|---|---|
# | `LapTime` | lap time in seconds | degradation target |
# | `LapNumber`, `TotalLaps` | lap index, race length | fuel load, race progress |
# | `Compound`, `TyreLife`, `FreshTyre` | tyre type, laps on this set, new or used set | main degradation features |
# | `Stint` | 1 = first set of tyres, 2 = after the first stop … | stint features, finding stops |
# | `PitInTime`, `PitOutTime` | time the car entered / left the pit lane | pit labels, removing pit laps |
# | `TrackStatus` | codes: 1 green, 2 yellow, 4 safety car, 5 red flag, 6/7 virtual safety car | removing neutralised laps |
# | `IsAccurate`, `Deleted` | FastF1 quality flags | cleaning |
# | `Position`, `Time` | race position, time the lap ended | traffic / gap features |
# | `AirTemp`, `TrackTemp`, `Humidity`, `Rainfall` | weather during the lap | features; removing wet laps |

# %%
cols = ["Season", "EventName", "Driver", "Team", "LapNumber", "LapTime", "Compound", "TyreLife",
        "Stint", "PitInTime", "PitOutTime", "TrackStatus", "Position", "TrackTemp", "AirTemp", "Rainfall"]
raw[cols].sample(8, random_state=1).sort_values(["Season", "LapNumber"])

# %%
raw[["LapTime", "TyreLife", "TrackTemp", "AirTemp", "Humidity", "Position"]].describe().round(2)

# %% [markdown]
# ### Races and laps per season

# %%
per_season = raw.groupby("Season").agg(races=("RaceId", "nunique"), laps=("LapNumber", "size"),
                                       drivers=("Driver", "nunique")).reset_index()
per_season.to_csv(config.RESULTS_DIR / "data_per_season.csv", index=False)
per_season

# %%
fig, ax = plt.subplots(figsize=(7, 3.5))
bars = ax.bar(per_season["Season"].astype(str), per_season["laps"],
              color=["#257de0"] * 4 + ["#f47230"], width=0.6)
ax.bar_label(bars, labels=[f"{v:,}" for v in per_season["laps"]], padding=3, fontsize=9)
ax.set(title="Raw race laps per season", ylabel="Laps", xlabel="")
ax.set_ylim(0, per_season["laps"].max() * 1.15)
savefig(fig, "01_laps_per_season"); plt.show()

# %% [markdown]
# ### Compound usage by season (interactive, plotly)
# Share of laps on each tyre type. Intermediate and wet tyres are used in the rain and are removed later.

# %%
usage = (raw.groupby(["Season", "Compound"]).size() / raw.groupby("Season").size()).rename("share").reset_index()
order = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
fig = px.bar(usage, x="Season", y="share", color="Compound", category_orders={"Compound": order},
             color_discrete_map={**config.COMPOUND_COLORS, "INTERMEDIATE": "#00b894", "WET": "#257de0"},
             template=PLOTLY_TEMPLATE, title="Share of race laps by tyre compound")
fig.update_layout(yaxis_tickformat=".0%", bargap=0.35)
save_plotly(fig, "01_compound_usage"); fig.show()

# %% [markdown]
# ### The race calendar in the data
# Round order is taken from the race date, which matters for experiment E3 ("first N races of 2026").

# %%
cal = raw.groupby(["Season", "RoundOrder", "EventName", "Circuit"]).agg(
    laps=("LapNumber", "size"), date=("EventDate", "first")).reset_index()
cal[cal["Season"] == 2026]

# %% [markdown]
# **Summary.** About 127,000 raw race laps from 114 races. This is well above the course minimum of ~10,000 samples, and after cleaning (notebook 02) about 90,000 laps remain for the degradation model and about 102,000 for the pit-stop model.
