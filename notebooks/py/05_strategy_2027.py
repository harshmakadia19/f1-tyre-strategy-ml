# %% [markdown]
# # 05 · Task C – Strategy simulation for 2026 and the 2027 tyres (experiment E6)
#
# **Question (RQ3):** if the 2027 Pirelli tyres degrade 10–30 % more than the 2026 tyres, how does the fastest race strategy change, and at which circuits does a two-stop become optimal?
#
# **Important wording.** There is no race data for 2027. This is a *scenario analysis*: "if degradation rises by X %, our model implies Y". It is not a forecast of what teams will do.
#
# ## The simulator
#
# A strategy is a list of stints $(c_1, L_1), \dots, (c_K, L_K)$: compound $c_k$ driven for $L_k$ laps, with $\sum_k L_k = N$ race laps and $K-1$ pit stops. Its race time, up to terms that are the same for every strategy, is
#
# $$T = \sum_{k=1}^{K}\Big[L_k\,\delta(c_k) + m\sum_{a=1}^{L_k}\widehat{\text{deg}}(c_k, a, s_k, k)\Big] + (K-1)\,P$$
#
# | Symbol | Meaning | Where it comes from |
# |---|---|---|
# | $\delta(c)$ | fresh-tyre race pace of compound $c$ relative to HARD | fixed-effects regression on that race's 2026 laps, shrunk to the 2026 average |
# | $\widehat{\text{deg}}$ | predicted `deg_delta` at tyre age $a$, for a stint that starts on lap $s_k$ as the $k$-th stint | Task A XGBoost model (all seasons, monotone in tyre age) |
# | $m$ | degradation multiplier: 1.0 = 2026, 1.1 / 1.2 / 1.3 = 2027 scenarios | scenario input |
# | $P$ | pit-lane time loss | measured per circuit from 2026 green-flag stops: in-lap + out-lap − 2 × normal lap |
#
# Fuel burn and the base lap time are identical for every strategy and cancel. **Legal strategies:** 1–3 stops, at least two different dry compounds, every stint at least 8 laps and at most the 95th-percentile stint length seen in 2026 for that compound, divided by $m$ (tyres that wear faster also last fewer laps). Every combination is enumerated (1-lap steps for 1- and 2-stops, 3-lap steps for 3-stops) and the fastest is kept.
#
# **Monotone constraint.** Gradient-boosted trees can produce wiggly curves and extrapolate flat. For the simulator, XGBoost is refitted with `monotone_constraints` so that predicted degradation can only stay level or grow with tyre age.

# %%
RECOMPUTE = False

import sys
sys.path.insert(0, "..")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from src import config, experiments
from src.cleaning import drop_wet_races
from src.data_loader import load_raw
from src.features import add_race_context, DEG_FEATURES
from src.strategy_sim import StrategySimulator, estimate_compound_offsets, estimate_pit_loss, final_field_slopes, stint_caps
from src.viz import set_style, savefig, save_plotly, PLOTLY_TEMPLATE

set_style()
RES = config.RESULTS_DIR
deg, pit = experiments.load_tables()
params = experiments.get_params(deg, pit)
ctx = add_race_context(drop_wet_races(load_raw()))

# %%
if RECOMPUTE:
    e6, sim_model = experiments.run_e6(deg, ctx, params)
else:
    import joblib
    e6 = pd.read_csv(RES / "e6_strategy.csv")
    sim_model = joblib.load(RES / "xgb_sim_model.joblib")
e6["short"] = e6["EventName"].str.replace(" Grand Prix", "")
print(f"{e6['RaceId'].nunique()} dry 2026 races simulated × {e6['multiplier'].nunique()} multipliers")

# %% [markdown]
# ## 1. Inputs measured from 2026 data

# %%
inputs = e6[e6["multiplier"] == 1.0][["short", "pit_loss", "offset_soft", "offset_medium"]].set_index("short").sort_values("pit_loss")
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
axes[0].barh(inputs.index, inputs["pit_loss"], color="#257de0", height=0.6)
axes[0].set(title="Pit-lane time loss per circuit (2026)", xlabel="Seconds")
y = np.arange(len(inputs))
axes[1].scatter(inputs["offset_soft"], y, color=config.COMPOUND_COLORS["SOFT"], label="SOFT", s=35)
axes[1].scatter(inputs["offset_medium"], y, color=config.COMPOUND_COLORS["MEDIUM"], label="MEDIUM", s=35)
axes[1].axvline(0, color="#666", lw=0.8)
axes[1].set(title="Fresh-tyre pace vs HARD (negative = faster)", xlabel="Seconds per lap")
axes[1].legend()
savefig(fig, "05_sim_inputs"); plt.show()
print(pd.read_csv(RES / "e6_stint_caps.csv"))

# %% [markdown]
# ## 2. What the multiplier does to the degradation curves (example circuit)

# %%
race_id = e6[e6["short"] == "Spanish"]["RaceId"].iloc[0] if (e6["short"] == "Spanish").any() else e6["RaceId"].iloc[0]
d26 = deg[deg["RaceId"] == race_id]
row = pd.Series({"track_temp": d26["track_temp"].median(), "air_temp": d26["air_temp"].median(),
                 "humidity": d26["humidity"].median(), "lap_time_ref": d26["lap_time_ref"].iloc[0],
                 "total_laps": d26["total_laps"].iloc[0]})
fs = final_field_slopes(deg)
slopes = {c: float(fs.get((race_id, c), fs.groupby(level=1).median().get(c, 0))) for c in config.DRY_COMPOUNDS}
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
ages = np.arange(1, 41)
for ax, comp in zip(axes, config.DRY_COMPOUNDS):
    X = pd.DataFrame({"tyre_life": ages, "stint_lap": ages, "compound_hardness": config.COMPOUND_HARDNESS[comp],
                      "fresh_tyre": 1, "stint_number": 2, "track_temp": row["track_temp"], "air_temp": row["air_temp"],
                      "humidity": row["humidity"], "race_progress": (15 + ages) / row["total_laps"],
                      "laps_remaining": row["total_laps"] - 15 - ages, "lap_time_ref": row["lap_time_ref"],
                      "total_laps": row["total_laps"], "gap_ahead": 2.6, "in_traffic": 0, "position": 10,
                      "era_2026": 1, "field_slope": slopes[comp]})[DEG_FEATURES]
    base = sim_model.predict(X)
    for m, a in zip(config.DEG_MULTIPLIERS, [1.0, 0.75, 0.55, 0.35]):
        ax.plot(ages, base * m, color=config.COMPOUND_COLORS[comp], alpha=a, label=f"m = {m}")
    ax.set(title=comp, xlabel="Tyre age (laps)")
axes[0].set_ylabel("Predicted deg_delta (s)"); axes[0].legend(fontsize=8)
fig.suptitle(f"Predicted degradation, {d26['EventName'].iloc[0]} 2026 conditions, scaled by m", fontweight="bold", y=1.04)
savefig(fig, "05_deg_curves_multipliers"); plt.show()

# %% [markdown]
# ## 3. Validation at m = 1.0: does the simulator reproduce 2026?

# %%
v = e6[e6["multiplier"] == 1.0][["short", "best_strategy", "best_stops", "winner_stops", "median_stops", "share_one_stop", "two_stop_gain_s"]]
v["match_winner"] = v["best_stops"] == v["winner_stops"]
v["match_field_median"] = v["best_stops"] == v["median_stops"].round()
print(f"Simulator agrees with the winner's number of stops in {v['match_winner'].mean():.0%} of races, "
      f"with the field median in {v['match_field_median'].mean():.0%}.")
v.to_csv(RES / "e6_validation_2026.csv", index=False)
v.round(2)

# %%
ct = pd.crosstab(v["best_stops"], v["winner_stops"], rownames=["Simulator best stops"], colnames=["Winner's real stops"])
fig, ax = plt.subplots(figsize=(4.5, 3.2))
sns.heatmap(ct, annot=True, fmt="d", cmap="Blues", cbar=False, linewidths=1, ax=ax)
ax.set_title("Simulator vs real winner (2026)")
savefig(fig, "05_validation_confusion"); plt.show()

# %% [markdown]
# ## 4. The 2027 what-if: best number of stops per circuit × degradation multiplier

# %%
piv = e6.pivot(index="short", columns="multiplier", values="best_stops")
gain = e6.pivot(index="short", columns="multiplier", values="two_stop_gain_s")
piv = piv.loc[gain[1.0].sort_values().index]
gain = gain.loc[piv.index]
fig, axes = plt.subplots(1, 2, figsize=(12, 6.5), sharey=True)
sns.heatmap(piv, annot=True, fmt=".0f", cmap=sns.color_palette(["#d6e6f9", "#f8c9ad", "#b7ebdc"], as_cmap=True),
            vmin=0.5, vmax=3.5, cbar=False, linewidths=1, linecolor="white", ax=axes[0])
axes[0].set(title="Fastest number of stops", xlabel="Degradation multiplier m", ylabel="")
lim = np.nanmax(np.abs(gain.values))
sns.heatmap(gain, annot=True, fmt=".1f", cmap="RdBu_r", center=0, vmin=-lim, vmax=lim, linewidths=1,
            linecolor="white", cbar_kws={"label": "1-stop time minus 2-stop time (s)"}, ax=axes[1])
for i in range(gain.shape[0]):           # cells where a one-stop is no longer possible
    for j in range(gain.shape[1]):
        if np.isnan(gain.values[i, j]):
            axes[1].add_patch(plt.Rectangle((j, i), 1, 1, color="#e6e6e6", ec="white", lw=1))
            axes[1].text(j + 0.5, i + 0.5, "no 1-stop", ha="center", va="center", fontsize=7, color="#444")
axes[1].set(title="Two-stop advantage (positive = 2-stop faster)",
            xlabel="Degradation multiplier m\n(grey = tyres no longer last a one-stop)", ylabel="")
savefig(fig, "05_strategy_heatmap"); plt.show()

# %%
summary = e6.groupby("multiplier").agg(circuits=("RaceId", "nunique"),
                                       one_stop=("best_stops", lambda s: (s == 1).sum()),
                                       two_stop=("best_stops", lambda s: (s == 2).sum()),
                                       three_stop=("best_stops", lambda s: (s == 3).sum()),
                                       mean_two_stop_gain_s=("two_stop_gain_s", "mean")).reset_index()
summary["share_multi_stop"] = 1 - summary["one_stop"] / summary["circuits"]
summary.to_csv(RES / "e6_summary.csv", index=False)
summary.round(2)

# %% [markdown]
# ### Sensitivity: is it the lap-time loss or the shorter tyre life?
# Same simulation, but the stint-length limits stay at their 2026 values for every $m$ (only lap-time degradation is scaled).

# %%
fixed = pd.read_csv(RES / "e6_strategy_fixedcaps.csv")
comp = pd.DataFrame({
    "multi-stop circuits (tyre life shrinks with m)": e6.groupby("multiplier")["best_stops"].apply(lambda s: (s > 1).sum()),
    "multi-stop circuits (tyre life fixed)": fixed.groupby("multiplier")["best_stops"].apply(lambda s: (s > 1).sum()),
    "mean 2-stop advantage, fixed life (s)": fixed.groupby("multiplier")["two_stop_gain_s"].mean()})
comp.to_csv(RES / "e6_caps_sensitivity.csv")
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(comp.index, comp.iloc[:, 0], "o-", color="#f47230", label="Tyre life shrinks as 1/m")
ax.plot(comp.index, comp.iloc[:, 1], "s--", color="#257de0", label="Tyre life fixed at 2026 values")
ax.set(xlabel="Degradation multiplier m", ylabel="Circuits where ≥2 stops is fastest",
       title=f"What flips strategies? ({e6['RaceId'].nunique()} circuits)", xticks=config.DEG_MULTIPLIERS)
ax.legend()
savefig(fig, "05_caps_sensitivity"); plt.show()
comp.round(2)

# %% [markdown]
# ### Break-even multiplier
# For each circuit, the smallest degradation increase at which a two-stop becomes faster than a one-stop (linear interpolation of the two-stop advantage on a fine grid of $m$).

# %%
fine = []
offs_race, offs_glob = estimate_compound_offsets(deg)
pit_loss = estimate_pit_loss(ctx)
caps = stint_caps(ctx)
fsl = final_field_slopes(deg)
glob_fs = fsl.groupby(level=1).median().to_dict()
d26 = deg[deg["Season"] == 2026]
circ = d26.groupby("RaceId").agg(track_temp=("track_temp", "median"), air_temp=("air_temp", "median"),
                                 humidity=("humidity", "median"), lap_time_ref=("lap_time_ref", "first"),
                                 total_laps=("total_laps", "first"), EventName=("EventName", "first"))
grid = np.round(np.arange(1.0, 2.01, 0.05), 2)

def break_even(sim, scale_caps):
    """Smallest m at which >= 2 stops beats (or is forced over) a one-stop."""
    for m in grid:
        b = sim.best_strategies(m, max_stops=2, scale_caps=scale_caps)
        t = b.set_index("stops")["time"] if len(b) else pd.Series(dtype=float)
        if 1 not in t.index:          # one-stop no longer possible: tyres do not last
            return m, "1-stop impossible"
        if 2 in t.index and t[2] < t[1]:
            return m, "2-stop faster"
    return np.nan, "beyond +100%"

for rid, c in circ.iterrows():
    offs = {k: float(offs_race[(offs_race["RaceId"] == rid) & (offs_race["Compound"] == k)]["offset"].iloc[0]) for k in ["SOFT", "MEDIUM"]}
    sim = StrategySimulator(sim_model, DEG_FEATURES, c, offs, float(pit_loss.get(rid, pit_loss.median())), caps,
                            field_slopes={k: float(fsl.get((rid, k), glob_fs.get(k, 0))) for k in config.DRY_COMPOUNDS})
    m1, why1 = break_even(sim, True)
    m2, why2 = break_even(sim, False)
    fine.append({"circuit": c["EventName"].replace(" Grand Prix", ""), "break_even_m": m1, "reason": why1,
                 "break_even_m_fixed_life": m2, "reason_fixed_life": why2})
be = pd.DataFrame(fine).sort_values(["break_even_m", "break_even_m_fixed_life"])
be.to_csv(RES / "e6_break_even.csv", index=False)
be

# %%
b = be.copy()
b["plot"] = b["break_even_m"].fillna(2.05) - 1
fig, ax = plt.subplots(figsize=(8, 6.5))
colors = b["reason"].map({"2-stop faster": "#f47230", "1-stop impossible": "#257de0", "beyond +100%": "#cccccc"})
ax.barh(b["circuit"], b["plot"], color=colors, height=0.6)
for i, (v_, m_) in enumerate(zip(b["plot"], b["break_even_m"])):
    ax.text(v_ + 0.01, i, f"+{(m_ - 1) * 100:.0f}%" if pd.notna(m_) else "> +100%", va="center", fontsize=8)
for x in [0.1, 0.2, 0.3]:
    ax.axvline(x, color="#999", ls=":", lw=1)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#f47230", label="two-stop becomes faster"),
                   Patch(color="#257de0", label="tyres no longer last a one-stop")],
          loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"+{x:.0%}"))
ax.set(title="Extra degradation needed before a one-stop stops being optimal", xlabel="Degradation increase vs 2026")
ax.invert_yaxis()
savefig(fig, "05_break_even"); plt.show()

# %% [markdown]
# ## 5. Interactive: every strategy family at one circuit

# %%
allst = pd.read_csv(RES / "e6_all_strategies.csv").merge(e6[["RaceId", "short"]].drop_duplicates(), on="RaceId")
fig = px.line(allst, x="multiplier", y="gap_to_best", color="stops", facet_col="short", facet_col_wrap=5,
              markers=True, template=PLOTLY_TEMPLATE, height=900,
              color_discrete_map={1: "#257de0", 2: "#f47230", 3: "#00b894"},
              title="Time lost vs the best strategy, by number of stops (0 = optimal)")
fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
fig.update_yaxes(title="", matches=None); fig.update_xaxes(title="")
save_plotly(fig, "05_strategy_families"); fig.show()

# %% [markdown]
# ## Summary and limitations
# * The simulator is deliberately simple: no traffic, no safety cars, no undercut/overcut, no tyre warm-up, no team-specific pace. Real teams also choose one-stops to protect track position, which the simulator does not value.
# * Degradation multipliers scale the 2026 *predicted* curves uniformly; Pirelli's 2027 change targets **thermal** degradation, which will hit hot circuits and soft compounds harder than a uniform factor implies.
# * Scaling only the lap-time loss hardly changes the optimum; the switch to two stops comes mainly from **shorter usable tyre life**. For Pirelli's 2027 goal this suggests that *how long a tyre lasts* matters more than *how fast it fades*.
# * Compound offsets in 2026 are tiny, which itself is a finding: with the 2026 cars, fresh softer tyres barely pay back their extra wear in the race.
