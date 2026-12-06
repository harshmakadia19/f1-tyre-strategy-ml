# %% [markdown]
# # 02 · Preprocessing and exploratory data analysis
#
# Raw lap times mix many effects: the tyre, the fuel load, traffic, safety cars, rain, mistakes. Before any model can learn **tyre degradation** we must (1) remove laps that do not measure it, (2) correct for fuel, and (3) define targets that let us pool laps from different circuits. Then we explore the data with plots.

# %%
import sys
sys.path.insert(0, "..")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

from src import config
from src.data_loader import load_raw
from src.cleaning import drop_wet_races
from src.features import add_race_context, build_all, DEG_FEATURES, PIT_FEATURES
from src.strategy_sim import actual_stops, count_stops, estimate_compound_offsets
from src.viz import set_style, savefig, save_plotly, PLOTLY_TEMPLATE

set_style()
C = config.COMPOUND_COLORS
E = config.ERA_COLORS
raw = load_raw()
deg, pit, log = build_all(raw)
deg["era"] = np.where(deg["era_2026"] == 1, "2026", "2022-2025")
pit["era"] = np.where(pit["era_2026"] == 1, "2026", "2022-2025")
ctx = add_race_context(drop_wet_races(raw))

# %% [markdown]
# ## 1. Cleaning rules
#
# Each rule removes laps that would corrupt the degradation signal:
#
# 1. **Wet races** – rain changes everything about tyre behaviour; a race is dropped when more than 5 % of its laps used intermediate or wet tyres.
# 2. **Non-dry laps** – any remaining intermediate/wet laps or laps with rain.
# 3. **Lap 1** – standing start and first-lap traffic.
# 4. **Pit-in and pit-out laps** – include the slow pit-lane detour.
# 5. **Yellow flag, safety car, virtual safety car, red flag** – everyone drives slowly on purpose.
# 6. **Missing data**.
# 7. **Inaccurate / deleted laps** – FastF1 timing-sync flag, laps deleted for track limits, laps interpolated by FastF1.
# 8. **Outliers** – laps slower than 107 % of the driver's median for the stint (mistakes, traffic jams, damage).
# 9. **Short stints** – stints with fewer than 6 clean laps cannot show a degradation trend.

# %%
log.to_csv(config.RESULTS_DIR / "cleaning_log.csv", index=False)
log

# %%
steps = log.iloc[1:-1]
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(steps["rule"][::-1], steps["removed_total"][::-1], color="#257de0", height=0.6)
for y, v in enumerate(steps["removed_total"][::-1]):
    ax.text(v + 150, y, f"{v:,}", va="center", fontsize=9)
ax.set(title=f"Laps removed by each cleaning rule (raw {log.iloc[0, 2:].sum():,} → clean {len(deg):,})",
       xlabel="Laps removed")
savefig(fig, "02_cleaning_removed"); plt.show()

# %% [markdown]
# ## 2. Fuel correction
#
# A car starts with a full tank (≈ 110 kg until 2025, ≈ 70 kg in 2026) and gets lighter, so it gets **faster** every lap. This hides tyre degradation: a tyre that loses 0.05 s per lap on a car that gains 0.05 s per lap from fuel burn looks perfectly stable.
#
# A widely used rule of thumb is that each kilogram of fuel costs about 0.03 s per lap. With fuel burned evenly over the race:
#
# $$k = 0.03\ \tfrac{\text{s}}{\text{kg}} \times \frac{\text{fuel}_{\text{race}}\ (\text{kg})}{N_{\text{laps}}} \qquad t^{\text{corr}}_{\ell} = t_{\ell} - k \cdot (N_{\text{laps}} - \ell)$$
#
# where $t_\ell$ is the lap time of lap $\ell$. The correction makes every lap look as if it were driven with an empty tank. Because 0.03 s/kg is an assumption, notebook 03 repeats the main experiments with 0.02 and 0.04 s/kg (sensitivity check).

# %%
ex = ctx[(ctx["Season"] == 2025) & (ctx["EventName"] == "Bahrain Grand Prix") & (ctx["Driver"] == "PIA")]
ex = ex[ex["green"] & ex["PitInTime"].isna() & ex["PitOutTime"].isna() & (ex["LapNumber"] > 1)]
fig, ax = plt.subplots(figsize=(9, 4))
top = ex["LapTime"].max() + 0.6
for i, (st, seg) in enumerate(ex.groupby("Stint")):
    ax.plot(seg["LapNumber"], seg["LapTime"], "o-", ms=3, color="#9c9c9c", lw=1.2,
            label="Raw lap time" if i == 0 else None)
    ax.plot(seg["LapNumber"], seg["lap_time_corr"], "o-", ms=3, color="#257de0", lw=1.6,
            label="Fuel-corrected" if i == 0 else None)
    ax.axvline(seg["LapNumber"].min() - 0.5, color="#cccccc", ls="--", lw=1)
    ax.text(seg["LapNumber"].min() + 0.3, top, f"Stint {int(st)}: {seg['Compound'].iloc[0].title()}",
            fontsize=9, color="#444444", va="top")
ax.set_ylim(top=top + 0.4)
ax.set(title="Why fuel correction matters: one driver, one race (2025 Bahrain GP)",
       xlabel="Lap", ylabel="Lap time (s)")
ax.legend(loc="lower left")
savefig(fig, "02_fuel_correction"); plt.show()

# %% [markdown]
# The grey line mixes two opposite effects: the tyres get slower while the car gets lighter. After the fuel correction (blue) every lap is put on an equal-fuel basis, so the **rise within each stint** is the tyre degradation we want to model, and the jump back down after each stop is the gain from fresh tyres. Gaps in the lines are pit laps and safety-car laps that the cleaning rules removed.

# %% [markdown]
# ## 3. Targets
#
# **Task A – degradation (regression).** Different circuits have lap times from 70 s to 110 s, and different cars differ by a second or more. We remove both by measuring each lap against the start of its own stint:
#
# $$\text{deg\_delta}_{\ell} = t^{\text{corr}}_{\ell} - \operatorname{median}\left(t^{\text{corr}}\ \text{of the first 3 clean laps of the stint}\right)$$
#
# A value of +0.8 means "this lap is 0.8 s slower than this driver was on these tyres when they were fresh". This lets us pool laps from every circuit, car and season.
#
# **Task B – pit stop (classification).** For each lap,
#
# $$\text{pit\_within\_2}_{\ell} = \mathbb{1}\left[\text{driver enters the pit lane on lap } \ell \text{ or } \ell+1\right]$$
#
# All racing laps of dry races are used here (also safety-car laps, because many stops happen under a safety car). Red-flag laps are removed (every car enters the pit lane then, which is not a strategic stop), and a pit entry on a driver's final lap is a retirement, not a stop.

# %%
print(f"Degradation table: {len(deg):,} laps, {len(DEG_FEATURES)} features")
print(f"Pit-stop table:    {len(pit):,} laps, {len(PIT_FEATURES)} features, "
      f"{pit['pit_within_2'].mean():.1%} positive")
deg[["deg_delta"] + DEG_FEATURES].describe().T.round(3)

# %% [markdown]
# ## 4. Feature engineering
#
# | Feature | Meaning (why it should matter) |
# |---|---|
# | `tyre_life` | laps on this set of tyres, including earlier sessions (main driver of wear) |
# | `stint_lap` | laps since this stint started (differs from tyre_life for used sets) |
# | `compound_hardness` | SOFT = 0, MEDIUM = 1, HARD = 2 (softer = more grip, more wear) |
# | `fresh_tyre` | 1 if the set was new when fitted |
# | `stint_number` | 1st, 2nd, 3rd set of the race |
# | `track_temp`, `air_temp`, `humidity` | hot tracks overheat tyres |
# | `race_progress`, `laps_remaining` | how far into the race (track rubbers in, fuel burns) |
# | `lap_time_ref` | 20th-percentile lap time of the race: a proxy for track length and speed that also exists for unseen circuits |
# | `total_laps` | race length |
# | `gap_ahead`, `in_traffic` | seconds to the car in front; < 1 s = "dirty air", which overheats tyres |
# | `position` | race position |
# | `era_2026` | 1 for 2026 laps, lets one model learn the regulation change |
# | `field_slope` | **race-so-far degradation rate** (s/lap) of the whole field on this compound, fitted only on laps completed *before* this lap. It tells the model how hard today's track is on the tyres, which the pre-race features cannot see. |
#
# The pit-stop model adds: `recent_deg_slope` (slope of the driver's own lap times over the last 5 laps), `pace_vs_stint_best` (how much slower than the stint's best lap), `used_two_compounds` (has the mandatory second compound been used yet), `under_sc_or_vsc` / `sc_prev_lap` (stops are cheaper under a safety car), `pits_prev_lap_field`, `pits_last3_field`, `field_pitted_share` (teams react to rivals' stops), and position/gaps of the previous lap. **Every pit feature only uses information available before the decision** (values from the previous lap), so the slow pit-entry lap cannot leak into its own features.
#
# **Encoding and scaling.** Tree models (Random Forest, XGBoost) use the raw values. For the linear models (Ridge, Logistic Regression) the compound is one-hot encoded, missing values are filled with the training median, and numeric features are standardised, $z = (x-\mu)/\sigma$, with $\mu,\sigma$ fitted **on the training folds only** (inside a scikit-learn `Pipeline`).

# %% [markdown]
# ## 5. Exploratory data analysis
# ### 5.1 The key plot: degradation curves, old era vs 2026

# %%
d = deg[deg["tyre_life"] <= 40]
g = sns.relplot(data=d, x="tyre_life", y="deg_delta", hue="Compound", col="era", kind="line",
                hue_order=config.DRY_COMPOUNDS, palette=C, errorbar=("ci", 95), estimator="mean",
                height=3.6, aspect=1.25, facet_kws={"sharey": True})
g.set_axis_labels("Tyre age (laps)", "deg_delta (s slower than stint start)")
g.set_titles("{col_name}")
g.figure.suptitle("Average degradation curve by compound and era (95% CI)", y=1.03, fontweight="bold")
for ax in g.axes.flat:
    ax.axhline(0, color="#999999", lw=0.8)
savefig(g.figure, "02_deg_curves_by_era"); plt.show()

# %% [markdown]
# ### 5.2 Degradation rate (s/lap) per stint
# A linear fit of `deg_delta` against `stint_lap` for each stint gives its degradation rate. Its distribution shows how different 2026 is.

# %%
def stint_slope(gr):
    return np.polyfit(gr["stint_lap"], gr["deg_delta"], 1)[0] if len(gr) >= 8 else np.nan
slopes = (deg.groupby(["RaceId", "Driver", "Stint", "Compound", "era", "Circuit", "Season"])
             .apply(stint_slope, include_groups=False).dropna().rename("slope").reset_index())
slopes.to_csv(config.RESULTS_DIR / "stint_slopes.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 4))
sns.boxplot(data=slopes, x="Compound", y="slope", hue="era", order=config.DRY_COMPOUNDS,
            palette=E, showfliers=False, width=0.6, ax=ax)
ax.axhline(0, color="#999999", lw=0.8)
ax.set(title="Degradation rate per stint", ylabel="Seconds lost per lap", xlabel="")
savefig(fig, "02_stint_slopes"); plt.show()
slopes.groupby(["era", "Compound"])["slope"].describe()[["count", "mean", "50%", "std"]].round(3)

# %% [markdown]
# ### 5.3 Stint lengths by compound and era

# %%
stints = (ctx[ctx["Compound"].isin(config.DRY_COMPOUNDS)]
          .groupby(["RaceId", "Driver", "Stint", "Compound", "Season"])["LapNumber"]
          .agg(lambda s: s.max() - s.min() + 1).rename("length").reset_index())
stints["era"] = np.where(stints["Season"] == 2026, "2026", "2022-2025")
fig, ax = plt.subplots(figsize=(8, 4))
sns.violinplot(data=stints[stints["length"] >= 3], x="Compound", y="length", hue="era", split=True,
               order=config.DRY_COMPOUNDS, palette=E, inner="quartile", cut=0, ax=ax)
ax.set(title="How long each stint lasts", ylabel="Stint length (laps)", xlabel="")
savefig(fig, "02_stint_lengths"); plt.show()
stints.groupby(["era", "Compound"])["length"].median().unstack()

# %% [markdown]
# ### 5.4 Number of pit stops per driver per race
# Counting finishers only (a car that retires early makes fewer stops for the wrong reason). Tyre changes during a red-flag stoppage are not counted as stops.

# %%
rows = []
for season in config.SEASONS:
    a = actual_stops(ctx, season)
    a["Season"] = season
    rows.append(a)
stops_race = pd.concat(rows)
stops_race.to_csv(config.RESULTS_DIR / "actual_stops_per_race.csv", index=False)

d2 = ctx[ctx["Compound"].isin(config.DRY_COMPOUNDS)]
last = d2.sort_values("LapNumber").groupby(["RaceId", "Driver"]).tail(1)
fin = last[last["LapNumber"] >= last["TotalLaps"] - 1].copy()
fin["stops"] = fin.join(count_stops(ctx).rename("s"), on=["RaceId", "Driver"])["s"].clip(upper=4)
share = fin.groupby("Season")["stops"].value_counts(normalize=True).rename("share").reset_index()
piv = share.pivot(index="Season", columns="stops", values="share").fillna(0)
fig, ax = plt.subplots(figsize=(8, 3.8))
left = np.zeros(len(piv))
cols = {1: "#257de0", 2: "#f47230", 3: "#00b894", 4: "#6a4ce2", 0: "#9c9c9c"}
for s in sorted(piv.columns):
    ax.barh(piv.index.astype(str), piv[s], left=left, color=cols.get(s, "#999"), height=0.6,
            label=f"{int(s)} stop" + ("s" if s != 1 else ""), edgecolor="white", linewidth=2)
    for i, v in enumerate(piv[s]):
        if v > 0.06:
            ax.text(left[i] + v / 2, i, f"{v:.0%}", ha="center", va="center", color="white", fontsize=9)
    left += piv[s].values
ax.set(title="Pit stops per finisher (dry races)", xlabel="Share of finishers")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
ax.legend(ncol=5, bbox_to_anchor=(0.5, -0.22), loc="upper center")
savefig(fig, "02_stops_per_season"); plt.show()
print("Share of dry races won with a one-stop:")
print(stops_race.groupby("Season")["winner_stops"].apply(lambda s: (s == 1).mean()).round(2))

# %% [markdown]
# ### 5.5 Degradation vs track temperature

# %%
r = slopes.merge(deg.groupby("RaceId")["track_temp"].median().rename("track_temp"), on="RaceId")
g = sns.lmplot(data=r, x="track_temp", y="slope", hue="era", palette=E, scatter_kws={"s": 6, "alpha": 0.25},
               line_kws={"lw": 2.5}, height=4, aspect=1.6, robust=False)
g.ax.set(ylim=(-0.2, 0.3), xlabel="Median track temperature of the race (°C)", ylabel="Stint degradation rate (s/lap)",
         title="Hotter track, faster degradation?")
savefig(g.figure, "02_deg_vs_track_temp"); plt.show()
print("Pearson r (stint slope vs track temp):", r.groupby("era")[["slope", "track_temp"]].corr().iloc[0::2, 1].round(3).to_dict())

# %% [markdown]
# ### 5.6 Correlation heatmap of numeric features

# %%
corr = deg[DEG_FEATURES + ["deg_delta"]].corr(method="spearman")
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f",
            annot_kws={"size": 7}, linewidths=0.5, cbar_kws={"shrink": 0.7, "label": "Spearman ρ"}, ax=ax)
ax.set_title("Spearman correlation between features and the target")
savefig(fig, "02_correlation_heatmap"); plt.show()

# %% [markdown]
# ### 5.7 Which circuits changed most from 2025 to 2026? (interactive)

# %%
circ = (slopes[slopes["Season"].isin([2025, 2026])].groupby(["Circuit", "Season"])["slope"].median()
        .unstack().dropna())
circ.columns = ["2025", "2026"]
circ = circ.sort_values("2026")
circ.to_csv(config.RESULTS_DIR / "circuit_deg_2025_vs_2026.csv")
fig = go.Figure()
for i, (name, row) in enumerate(circ.iterrows()):
    fig.add_trace(go.Scatter(x=[row["2025"], row["2026"]], y=[name, name], mode="lines",
                             line=dict(color="#cccccc", width=2), showlegend=False, hoverinfo="skip"))
fig.add_trace(go.Scatter(x=circ["2025"], y=circ.index, mode="markers", name="2025",
                         marker=dict(color=E["2022-2025"], size=10)))
fig.add_trace(go.Scatter(x=circ["2026"], y=circ.index, mode="markers", name="2026",
                         marker=dict(color=E["2026"], size=10)))
fig.update_layout(template=PLOTLY_TEMPLATE, height=600, title="Median stint degradation rate per circuit, 2025 vs 2026",
                  xaxis_title="Seconds lost per lap", yaxis_title="")
save_plotly(fig, "02_circuit_deg_dumbbell"); fig.show()

# %%
fig, ax = plt.subplots(figsize=(7, 7))
y = np.arange(len(circ))
ax.hlines(y, circ["2025"], circ["2026"], color="#cccccc", lw=2)
ax.scatter(circ["2025"], y, color=E["2022-2025"], s=40, label="2025", zorder=3)
ax.scatter(circ["2026"], y, color=E["2026"], s=40, label="2026", zorder=3)
ax.set_yticks(y, circ.index, fontsize=8)
ax.axvline(0, color="#999999", lw=0.8)
ax.set(title="Median degradation rate per circuit, 2025 vs 2026", xlabel="Seconds lost per lap")
ax.legend(loc="lower right")
savefig(fig, "02_circuit_deg_2025_vs_2026"); plt.show()

# %% [markdown]
# ### 5.8 When do pit stops happen, and how rare are they?

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 2]})
counts = pit["pit_within_2"].value_counts().sort_index()
axes[0].bar(["No stop in\nnext 2 laps", "Stop within\n2 laps"], counts.values, color=["#9c9c9c", "#f47230"], width=0.6)
for i, v in enumerate(counts.values):
    axes[0].text(i, v, f"{v:,}\n({v / counts.sum():.1%})", ha="center", va="bottom", fontsize=9)
axes[0].set(title="Class balance of pit_within_2", ylabel="Laps")
axes[0].set_ylim(0, counts.max() * 1.2)
stops_laps = pit[pit["pit_in"] == 1]
sns.histplot(data=stops_laps, x="race_progress", hue="era", stat="density", common_norm=False, bins=30,
             palette=E, element="step", fill=False, linewidth=2, ax=axes[1])
axes[1].set(title="Where in the race pit stops happen", xlabel="Race progress (lap / total laps)")
savefig(fig, "02_pit_balance_and_timing"); plt.show()

# %% [markdown]
# ### 5.9 Race pace of each compound (2022–2026)
#
# How much faster is a fresh SOFT or MEDIUM than a fresh HARD in the race? Estimated by a fixed-effects regression in each season (see `strategy_sim.estimate_compound_offsets`):
#
# $$t^{\text{corr}}_{i\ell} = \alpha_i + \delta_S[\text{SOFT}] + \delta_M[\text{MEDIUM}] + \sum_c \beta_c\,\text{stint\_lap}\,[c] + \gamma\,\ell + \varepsilon$$
#
# where $\alpha_i$ is a separate intercept for each driver in each race (removes car speed).

# %%
rows = []
for s in config.SEASONS:
    _, gl = estimate_compound_offsets(deg, season=s)
    rows += [{"Season": s, "Compound": c, "offset": gl[c]} for c in ["SOFT", "MEDIUM"]]
offs = pd.DataFrame(rows)
offs.to_csv(config.RESULTS_DIR / "compound_offsets_by_season.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 3.6))
sns.barplot(data=offs, x="Season", y="offset", hue="Compound", palette=C, width=0.6, ax=ax)
ax.axhline(0, color="#666666", lw=0.8)
ax.set(title="Fresh-tyre race pace vs HARD (negative = faster)", ylabel="Seconds per lap", xlabel="")
savefig(fig, "02_compound_offsets"); plt.show()
offs.pivot(index="Season", columns="Compound", values="offset").round(3)

# %% [markdown]
# ### 5.10 A whole race at a glance (interactive)
# Every clean lap of the 2026 Abu Dhabi Grand Prix (raced 6 December 2026), coloured by compound. Hover to see driver and tyre age.

# %%
race = deg[deg["RaceId"] == deg[deg["Season"] == 2026]["RaceId"].max()]
fig = px.scatter(race, x="LapNumber", y="lap_time_corr", color="Compound", color_discrete_map=C,
                 hover_data=["Driver", "tyre_life", "Stint"], template=PLOTLY_TEMPLATE, opacity=0.7,
                 title=f"Fuel-corrected lap times – {race['EventName'].iloc[0]} 2026")
fig.update_traces(marker=dict(size=5))
fig.update_layout(yaxis_title="Fuel-corrected lap time (s)", xaxis_title="Lap")
save_plotly(fig, "02_race_scatter_abu_dhabi_2026"); fig.show()

# %% [markdown]
# ## Take-aways from the EDA
#
# * Cleaning keeps about 70 % of the raw laps; the biggest removals are wet races, neutralised laps and pit laps.
# * Degradation is **small compared with lap-to-lap noise**: a tyre loses a few hundredths of a second per lap, while consecutive laps differ by a few tenths (traffic, driver management, battery use). This sets a ceiling on how well any model can predict individual laps.
# * 2026 looks different: the one-stop share rose, the SOFT degradation rate changed, and the race-pace gap between compounds almost disappeared. This is the distribution shift the models must cope with.
# * Pit stops are rare (about 6 % of laps are labelled positive), so accuracy will be misleading for Task B.
