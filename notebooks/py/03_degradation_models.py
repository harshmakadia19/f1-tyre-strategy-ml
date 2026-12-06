# %% [markdown]
# # 03 · Task A – Tyre degradation models (experiments E1–E4)
#
# **Goal:** predict `deg_delta`, how many seconds slower a lap is than the start of its stint, from the tyre and race state. Then ask **RQ1**: does a model trained on 2022–2025 cars still work on the 2026 cars, and how many 2026 races does it need to recover?
#
# Set `RECOMPUTE = True` to re-run every experiment (≈ 10 minutes on a laptop). With `False`, the notebook loads the result tables written by `python -m scripts.run_all`, and only refits the models needed for the plots.

# %%
RECOMPUTE = False

import sys
sys.path.insert(0, "..")
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import shap

from src import config, experiments, models
from src.data_loader import load_raw
from src.evaluate import error_by_bucket, regression_metrics
from src.features import DEG_FEATURES
from src.viz import set_style, savefig, save_plotly, PLOTLY_TEMPLATE

set_style()
RES = config.RESULTS_DIR
MC = config.MODEL_COLORS
deg, pit = experiments.load_tables()
params = experiments.get_params(deg, pit)
P = params["degradation"]
print(f"{len(deg):,} clean laps, {len(DEG_FEATURES)} features")
print(json.dumps(P, indent=1))

# %% [markdown]
# ## 1. The models and why each was chosen
#
# All models learn a function $\hat y = f(\mathbf{x})$ from the feature vector $\mathbf{x}$ of a lap to its degradation $y$ = `deg_delta`.
#
# **Mean baseline.** Always predicts the training mean $\bar y$. Any useful model must beat it.
#
# **Ridge regression (linear baseline).** A straight-line model $\hat y = \beta_0 + \sum_j \beta_j x_j$ fitted by minimising squared error plus a penalty on large coefficients:
#
# $$\min_{\boldsymbol\beta}\ \sum_{i=1}^{n}\left(y_i - \beta_0 - \mathbf{x}_i^\top\boldsymbol\beta\right)^2 + \alpha\lVert\boldsymbol\beta\rVert_2^2$$
#
# *Why:* fast, interpretable (each coefficient is "seconds per unit of feature", e.g. seconds lost per lap of tyre age), and it shows how much the non-linear models add. The penalty $\alpha$ keeps coefficients stable when features are correlated (tyre_life and stint_lap are). *Limitation:* it cannot represent curves (a tyre that is fine for 20 laps and then falls off a "cliff") or interactions (soft tyres on a hot track).
#
# **Random Forest.** An average of $B$ decision trees, each grown on a bootstrap sample of the laps and considering a random subset of features at each split:
#
# $$\hat y(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x})$$
#
# Each tree splits the data to reduce the squared error within its leaves. *Why:* captures non-linear effects and interactions (compound × temperature × age) automatically, needs no scaling, and averaging many decorrelated trees makes it robust to the noisy laps in this data.
#
# **XGBoost (gradient-boosted trees, main model).** Trees are added one at a time, each fitting what the previous ones got wrong:
#
# $$\hat y^{(m)}(\mathbf{x}) = \hat y^{(m-1)}(\mathbf{x}) + \eta\, f_m(\mathbf{x}), \qquad
# \mathcal{L} = \sum_i \ell\!\left(y_i, \hat y_i\right) + \sum_m \left(\gamma T_m + \tfrac{\lambda}{2}\lVert w_m\rVert^2\right)$$
#
# with learning rate $\eta$, $T_m$ leaves and leaf weights $w_m$ in tree $m$ (Chen and Guestrin). We use the **absolute-error loss** $\ell = |y-\hat y|$, because lap times have heavy tails (a lap stuck behind a slower car) and we report MAE. *Why:* boosting is usually the strongest method on tabular data, handles missing values natively (the race-so-far slope is missing at the start of a race), and supports SHAP explanations.
#
# **Hyper-parameters** were tuned with `RandomizedSearchCV` (12 random settings, 3-fold GroupKFold by race) on **2022–2025 only**; 2026 data was never used for tuning.
#
# ## 2. Evaluation protocol and metrics
#
# **Never split laps at random.** Two laps of the same stint are almost identical, so a random split puts near-copies in train and test and inflates the score. Every split keeps whole races (E1, E2, E3) or whole circuits (E4) together.
#
# $$\text{MAE} = \frac1n\sum_i |y_i - \hat y_i| \qquad \text{RMSE} = \sqrt{\frac1n\sum_i (y_i-\hat y_i)^2} \qquad R^2 = 1 - \frac{\sum_i (y_i-\hat y_i)^2}{\sum_i (y_i-\bar y)^2}$$
#
# MAE (seconds) is the main metric. We also report the **skill score** $1 - \text{MAE}_{\text{model}}/\text{MAE}_{\text{baseline}}$, the share of the baseline's error that the model removes.

# %% [markdown]
# ## 3. E1 – Within-era baseline (2022–2025, 5-fold GroupKFold by race)

# %%
if RECOMPUTE:
    e1, e1_oof = experiments.run_e1(deg, P)
else:
    e1 = pd.read_csv(RES / "e1_summary.csv")
    e1_oof = pd.read_parquet(RES / "e1_oof_predictions.parquet")
base_mae = e1.loc[e1["model"] == "Mean baseline", "MAE_mean"].iloc[0]
e1["skill_vs_baseline"] = 1 - e1["MAE_mean"] / base_mae
e1.sort_values("MAE_mean").round(3)

# %%
folds = pd.read_csv(RES / "e1_per_fold.csv")
order = ["Mean baseline", "Ridge", "Random Forest", "XGBoost"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, met in zip(axes, ["MAE", "R2"]):
    sns.barplot(data=folds, x="model", y=met, order=order, palette=[MC[m] for m in order],
                errorbar="sd", capsize=0.15, width=0.6, ax=ax)
    sns.stripplot(data=folds, x="model", y=met, order=order, color="#333333", size=4, ax=ax)
    ax.set(xlabel="", title=f"E1: {met} across 5 race-grouped folds" + (" (s)" if met == "MAE" else ""))
    ax.tick_params(axis="x", labelsize=9)
savefig(fig, "03_e1_model_comparison"); plt.show()

# %% [markdown]
# ### Error by compound and by tyre age (XGBoost, out-of-fold)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
bc = error_by_bucket(e1_oof, "deg_delta", "pred_XGBoost", "Compound")
axes[0].bar(bc["Compound"], bc["MAE"], color=[config.COMPOUND_COLORS[c] for c in bc["Compound"]], width=0.6)
for i, r in bc.iterrows():
    axes[0].text(i, r["MAE"], f"{r['MAE']:.2f}\nn={r['n']:,}", ha="center", va="bottom", fontsize=8)
axes[0].set(title="MAE by compound", ylabel="MAE (s)"); axes[0].set_ylim(0, bc["MAE"].max() * 1.3)
ba = error_by_bucket(e1_oof, "deg_delta", "pred_XGBoost", "tyre_life", bins=[0, 5, 10, 15, 20, 25, 30, 40, 80])
axes[1].bar(ba["tyre_life"].astype(str), ba["MAE"], color="#f47230", width=0.6)
axes[1].set(title="MAE by tyre age (laps)", ylabel="MAE (s)", xlabel="Tyre age bucket")
axes[1].tick_params(axis="x", labelsize=8)
savefig(fig, "03_e1_error_breakdown"); plt.show()

# %% [markdown]
# ### How much of the error can be removed at all? (noise floor)
#
# Two consecutive laps on the same tyres differ by traffic, driver lift-and-coast, battery deployment and small mistakes. If those effects are independent from lap to lap with spread $\sigma$, the difference of two laps has spread $\sqrt2\,\sigma$, so the **lap-to-lap noise** is estimated as $\operatorname{mean}|t_{\ell}-t_{\ell-1}|/\sqrt2$. A second, more generous floor is an *oracle* that knows the true straight-line trend of every individual stint (impossible in practice).

# %%
d = deg.sort_values(["RaceId", "Driver", "Stint", "LapNumber"])
diff = d.groupby(["RaceId", "Driver", "Stint"])["lap_time_corr"].diff()
noise = diff.abs().mean() / np.sqrt(2)
def line_resid(g):
    p = np.polyfit(g["stint_lap"], g["deg_delta"], 1)
    return (g["deg_delta"] - np.polyval(p, g["stint_lap"])).abs()
oracle = d.groupby(["RaceId", "Driver", "Stint"], group_keys=False).apply(line_resid, include_groups=False).mean()
floor = pd.DataFrame({"what": ["Lap-to-lap noise (pure randomness)", "Oracle: true line of every stint",
                               "XGBoost (E1)", "Mean baseline (E1)"],
                      "MAE (s)": [noise, oracle, e1.set_index("model").loc["XGBoost", "MAE_mean"], base_mae]})
floor.to_csv(RES / "noise_floor.csv", index=False)
floor.round(3)

# %% [markdown]
# ## 4. E2 – Cross-regulation test (train 2022–2025 → test 2026)
# The second setting trains *and* tests inside 2026 (GroupKFold by race): the best we could hope for with only 2026 data.

# %%
if RECOMPUTE:
    e2, e2_pred, _ = experiments.run_e2(deg, P)
else:
    e2 = pd.read_csv(RES / "e2_cross_regulation.csv")
    e2_pred = pd.read_parquet(RES / "e2_predictions.parquet")
e1_mae = e1.set_index("model")["MAE_mean"]
cross = e2[e2["setting"].str.startswith("Train")].set_index("model")
shift = pd.DataFrame({"E1 MAE (old era, held-out races)": e1_mae,
                      "E2 MAE (2026)": cross["MAE"], "E2 R2 (2026)": cross["R2"]})
shift["MAE increase"] = shift["E2 MAE (2026)"] / shift["E1 MAE (old era, held-out races)"] - 1
shift.loc[order].round(3)

# %%
fig, ax = plt.subplots(figsize=(8, 3.8))
x = np.arange(len(order)); w = 0.38
ax.bar(x - w / 2, shift.loc[order, "E1 MAE (old era, held-out races)"], w, color=config.ERA_COLORS["2022-2025"], label="E1: test on held-out 2022–25 races")
ax.bar(x + w / 2, shift.loc[order, "E2 MAE (2026)"], w, color=config.ERA_COLORS["2026"], label="E2: test on 2026")
for i, m in enumerate(order):
    ax.text(i + w / 2, shift.loc[m, "E2 MAE (2026)"] + 0.01, f"{shift.loc[m, 'MAE increase']:+.0%}", ha="center", fontsize=9)
ax.set_xticks(x, order); ax.set(ylabel="MAE (s)", title="E2: error rises when the rules change")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
savefig(fig, "03_e2_cross_regulation"); plt.show()
e2.round(3)

# %% [markdown]
# ### Where does the old-era model fail on 2026? Predicted vs actual curves

# %%
xgb_old = models.make_regressors(DEG_FEATURES, P)["XGBoost"]
old = deg[deg["Season"].isin(config.OLD_ERA)]
xgb_old.fit(old[DEG_FEATURES], old["deg_delta"])
xgb_all = models.make_regressors(DEG_FEATURES, P)["XGBoost"]
tr = deg[(deg["Season"] < 2026) | (deg["RoundOrder"] <= 12)]
xgb_all.fit(tr[DEG_FEATURES], tr["deg_delta"])
test26 = deg[(deg["Season"] == 2026) & (deg["RoundOrder"] > 12)].copy()
test26["old-era model"] = xgb_old.predict(test26[DEG_FEATURES])
test26["old + 12 races of 2026"] = xgb_all.predict(test26[DEG_FEATURES])
test26["age"] = test26["tyre_life"].clip(upper=35)
curves = (test26[test26["tyre_life"] <= 35].groupby(["Compound", "age"])
          [["deg_delta", "old-era model", "old + 12 races of 2026"]].mean().reset_index())
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, comp in zip(axes, config.DRY_COMPOUNDS):
    c = curves[curves["Compound"] == comp]
    ax.plot(c["age"], c["deg_delta"], color=config.COMPOUND_COLORS[comp], lw=2.5, label="Actual (mean)")
    ax.plot(c["age"], c["old-era model"], color="#257de0", ls="--", label="Trained on 2022–25")
    ax.plot(c["age"], c["old + 12 races of 2026"], color="#00b894", ls="-.", label="+ first 12 races of 2026")
    ax.axhline(0, color="#999", lw=0.8); ax.set(title=f"{comp}: 2026 races 13–22", xlabel="Tyre age (laps)")
axes[0].set_ylabel("deg_delta (s)"); axes[0].legend(fontsize=8, loc="upper left")
savefig(fig, "03_e2_pred_vs_actual_curves_2026"); plt.show()

# %% [markdown]
# ## 5. E3 – Adaptation curve: how many 2026 races are needed?
#
# Fixed test set: 2026 races 13–22. Training set: all of 2022–2025 plus the first $N$ races of 2026 ($N$ = 0, 2, 4, 8, 12), compared with training on the first $N$ races of 2026 only.

# %%
e3 = experiments.run_e3(deg, P) if RECOMPUTE else pd.read_csv(RES / "e3_adaptation.csv")
fig, ax = plt.subplots(figsize=(8, 4))
for m in ["Ridge", "Random Forest", "XGBoost"]:
    a = e3[(e3["model"] == m) & (e3["training"].str.startswith("2022"))]
    b = e3[(e3["model"] == m) & (e3["training"].str.startswith("first"))]
    ax.plot(a["N_2026_races"], a["MAE"], "o-", color=MC[m], label=f"{m}: 2022–25 + N races of 2026")
    ax.plot(b["N_2026_races"], b["MAE"], "s:", color=MC[m], alpha=0.8, label=f"{m}: N races of 2026 only")
ax.set_ylim(0.5, 0.9)
r2 = e3[(e3["model"] == "Ridge") & (e3["training"].str.startswith("first")) & (e3["N_2026_races"] == 2)]["MAE"].iloc[0]
ax.annotate(f"Ridge, 2 races only: {r2:.2f} s (off scale)", xy=(2, 0.9), xytext=(2.6, 0.86), fontsize=8,
            arrowprops=dict(arrowstyle="->", color="#666"))
ax.set(xlabel="N = number of 2026 races added to training", ylabel="MAE on 2026 races 13–22 (s)",
       title="E3: adaptation to the new regulations", xticks=config.ADAPTATION_N)
ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
savefig(fig, "03_e3_adaptation_curve"); plt.show()
e3.pivot_table(index=["training", "model"], columns="N_2026_races", values="MAE").round(3)

# %%
fig = px.line(e3, x="N_2026_races", y="MAE", color="model", line_dash="training", markers=True,
              color_discrete_map=MC, template=PLOTLY_TEMPLATE,
              title="E3 adaptation curve (interactive): MAE on 2026 races 13–22")
fig.update_layout(xaxis_title="2026 races in training", yaxis_title="MAE (s)")
save_plotly(fig, "03_e3_adaptation_curve"); fig.show()

# %% [markdown]
# ## 6. E4 – Unseen circuits (leave-one-circuit-out, all seasons)
# Every lap ever driven at one circuit is held out, and the model is trained on all other circuits. This mimics a brand-new track on the calendar (Madrid joined in 2026).

# %%
e4 = experiments.run_e4(deg, P) if RECOMPUTE else pd.read_csv(RES / "e4_leave_one_circuit_out.csv")
s4 = e4.groupby("model")[["MAE", "RMSE", "R2"]].agg(["mean", "std"]).round(3)
s4

# %%
piv = e4.pivot(index="circuit", columns="model", values="MAE")
piv["skill"] = 1 - piv["XGBoost"] / piv["Mean baseline"]
piv = piv.sort_values("XGBoost")
fig, ax = plt.subplots(figsize=(8, 7))
y = np.arange(len(piv))
ax.scatter(piv["Mean baseline"], y, color=MC["Mean baseline"], label="Mean baseline", s=30)
ax.scatter(piv["Ridge"], y, color=MC["Ridge"], label="Ridge", s=30, marker="s")
ax.scatter(piv["XGBoost"], y, color=MC["XGBoost"], label="XGBoost", s=40, marker="D")
ax.set_yticks(y, piv.index, fontsize=8)
ax.set(xlabel="MAE on the held-out circuit (s)", title="E4: error on circuits the model has never seen")
ax.legend(loc="lower right")
savefig(fig, "03_e4_unseen_circuits"); plt.show()

# %% [markdown]
# ## 7. Fuel-correction sensitivity
# The 0.03 s/kg fuel effect is an assumption. Re-running E1 (XGBoost, 3 folds) and E2 with 0.02 and 0.04 s/kg:

# %%
if RECOMPUTE:
    fuel = experiments.fuel_sensitivity(load_raw(), P)
else:
    fuel = pd.read_csv(RES / "fuel_sensitivity.csv")
fuel.round(4)

# %% [markdown]
# ## 8. Feature ablation: what makes the model robust to the rule change?
# XGBoost re-trained with groups of features removed (E1 = 5-fold within 2022–25, E2 = train 2022–25 → test 2026).

# %%
abl = experiments.run_ablation(deg, P) if RECOMPUTE else pd.read_csv(RES / "ablation.csv")
fig, ax = plt.subplots(figsize=(7.5, 4))
yy = np.arange(len(abl)); w = 0.38
ax.barh(yy - w / 2, abl["E1_MAE"], w, color=config.ERA_COLORS["2022-2025"], label="E1 (held-out 2022–25 races)")
ax.barh(yy + w / 2, abl["E2_MAE"], w, color=config.ERA_COLORS["2026"], label="E2 (2026)")
labels = abl["feature_set"].str.replace(" (pre-race features only)", "").str.replace(" (age, compound, fresh, stint)", "")
ax.set_yticks(yy, labels, fontsize=10); ax.invert_yaxis()
ax.set(xlabel="MAE (s)", title="Feature ablation (XGBoost)", xlim=(0.5, None))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8)
savefig(fig, "03_ablation"); plt.show()
abl.round(3)

# %% [markdown]
# ## 9. What did the model learn? Feature importance and SHAP
#
# **SHAP values** (Lundberg and Lee) split each prediction into additive contributions of the features,
# $\hat y(\mathbf{x}) = \phi_0 + \sum_j \phi_j(\mathbf{x})$, where $\phi_j$ is the average change in the prediction when feature $j$ is added, over all orders in which features could be added (the Shapley value from game theory). Positive $\phi_j$ = this feature makes the lap slower than the stint start.

# %%
imp = pd.Series(xgb_all.feature_importances_, index=DEG_FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(imp.index, imp.values, color="#f47230", height=0.6)
ax.set(title="XGBoost feature importance (gain share)", xlabel="Importance")
savefig(fig, "03_feature_importance"); plt.show()

# %%
sample = deg.sample(4000, random_state=config.RANDOM_STATE)
explainer = shap.TreeExplainer(xgb_all)
sv = explainer(sample[DEG_FEATURES])
plt.figure()
shap.summary_plot(sv.values, sample[DEG_FEATURES], show=False, max_display=12, plot_size=(8, 5))
plt.title("SHAP summary: how each feature pushes the prediction", fontweight="bold")
savefig(plt.gcf(), "03_shap_summary"); plt.show()

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, f in zip(axes, ["tyre_life", "field_slope"]):
    ax.scatter(sample[f], sv[:, f].values, c=sample["compound_hardness"].map({0: "#ec4647", 1: "#f2a600", 2: "#666666"}),
               s=6, alpha=0.5)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set(xlabel=f, ylabel="SHAP value (s)", title=f"SHAP dependence: {f}")
axes[0].set_xlim(0, 45)
savefig(fig, "03_shap_dependence"); plt.show()

# %% [markdown]
# ## 10. Ridge coefficients (interpretable baseline)
# Standardised coefficients: seconds of `deg_delta` per one standard deviation of each feature.

# %%
ridge = models.make_regressors(DEG_FEATURES, P)["Ridge"].fit(old[DEG_FEATURES], old["deg_delta"])
names = ridge.named_steps["prep"].get_feature_names_out()
pretty = {"compound_hardness_1.0": "MEDIUM (vs SOFT)", "compound_hardness_2.0": "HARD (vs SOFT)"}
coef = pd.Series(ridge.named_steps["model"].coef_,
                 index=[pretty.get(n.split("__")[1], n.split("__")[1]) for n in names]).sort_values()
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(coef.index, coef.values, color=np.where(coef.values > 0, "#f47230", "#257de0"), height=0.6)
ax.axvline(0, color="#666", lw=0.8)
ax.set(title="Ridge coefficients (2022–2025 model)", xlabel="Seconds per standard deviation")
savefig(fig, "03_ridge_coefficients"); plt.show()

# %% [markdown]
# ## Summary
# The tables above feed the Results section of the report. In short: tree models beat the linear baseline, which in turn barely beats the mean (H2); the old-era model loses accuracy on 2026 (H1), and adding 2026 races recovers part of it; unseen circuits are the hardest case. Most of the remaining error is lap-to-lap noise that no pre-lap feature can explain.
