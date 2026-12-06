# %% [markdown]
# # 04 · Task B – Pit-stop prediction (experiment E5)
#
# **Question (RQ2):** given the state of a car on a lap (tyre age, compound, pace loss, race situation), will the driver enter the pits **on this lap or the next**?
#
# Only about 6 % of laps are positive, so this is an **imbalanced** classification problem. A model that always says "no stop" is 94 % accurate and useless. We therefore compare imbalance strategies and judge models with precision–recall metrics.

# %%
RECOMPUTE = False

import sys
sys.path.insert(0, "..")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from sklearn.calibration import calibration_curve
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix, precision_recall_curve,
                             roc_curve, average_precision_score, roc_auc_score)

from src import config, experiments, models
from src.evaluate import best_f1_threshold
from src.features import PIT_FEATURES
from src.viz import set_style, savefig, save_plotly, PLOTLY_TEMPLATE

set_style()
RES = config.RESULTS_DIR
deg, pit = experiments.load_tables()
params = experiments.get_params(deg, pit)
print(f"{len(pit):,} laps, {pit['pit_within_2'].mean():.2%} positive, {len(PIT_FEATURES)} features")

# %% [markdown]
# ## 1. Models and imbalance handling
#
# **Logistic Regression (baseline).** Models the probability of a stop as
#
# $$p(\mathbf{x}) = \sigma(\beta_0 + \mathbf{x}^\top\boldsymbol\beta) = \frac{1}{1+e^{-(\beta_0 + \mathbf{x}^\top\boldsymbol\beta)}}$$
#
# fitted by minimising the (weighted) log-loss $-\sum_i w_{y_i}\left[y_i\log p_i + (1-y_i)\log(1-p_i)\right]$. *Why:* interpretable, gives probabilities, standard baseline for binary outcomes.
#
# **Random Forest** and **XGBoost** classifiers: the same tree ensembles as in Task A, with the log-loss. *Why:* the stop decision is strongly non-linear (nobody stops in the last laps; everyone stops under a safety car if they have not stopped yet; the mandatory second compound), which trees capture without hand-made interaction terms.
#
# **Imbalance strategies compared**
#
# | Strategy | Idea |
# |---|---|
# | (a) no handling | plain XGBoost, threshold 0.5 |
# | (b) class weights | errors on positive laps cost more: $w_1 = n_0/n_1 \approx 15$ (`scale_pos_weight` in XGBoost, `class_weight="balanced"` in scikit-learn) |
# | (c) SMOTE | create synthetic positive laps on the line between a positive lap and one of its $k$ positive neighbours, $\mathbf{x}_{\text{new}} = \mathbf{x}_i + u(\mathbf{x}_{nn}-\mathbf{x}_i)$, $u\sim U(0,1)$ (Chawla et al.), **on training folds only** |
# | (d) tuned threshold | class-weighted XGBoost, but the decision threshold is chosen to maximise F1 on validation races held out *inside* the training fold |
#
# **Metrics** (positive = "stops within 2 laps"):
#
# $$\text{Precision} = \frac{TP}{TP+FP} \quad \text{Recall} = \frac{TP}{TP+FN} \quad F_1 = \frac{2PR}{P+R}$$
#
# **PR-AUC** (average precision) is the main metric: the area under the precision–recall curve. A random model scores the positive rate (≈ 0.06), a perfect one 1.0. **ROC-AUC** is the probability that a random positive lap gets a higher score than a random negative lap. We also report two practical scores: the share of real stops for which the model raised an alarm on the pit lap or the lap before ("stops caught"), and false alarms per race.
#
# **Validation:** 5-fold GroupKFold by race over 2022–2026; XGBoost hyper-parameters tuned by inner 3-fold GroupKFold on PR-AUC.

# %%
if RECOMPUTE:
    e5, oof = experiments.run_e5(pit, params)
else:
    e5 = pd.read_csv(RES / "e5_summary.csv")
    oof = pd.read_parquet(RES / "e5_oof_predictions.parquet")
cols = ["model", "PR-AUC", "ROC-AUC", "Precision", "Recall", "F1", "Accuracy", "threshold",
        "stops_caught", "false_alarms_per_race"]
e5[cols].round(3)

# %%
per_fold = pd.read_csv(RES / "e5_per_fold.csv")
order = e5["model"].tolist()
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.barplot(data=per_fold, y="model", x="PR-AUC", order=order, color="#f47230", errorbar="sd", ax=axes[0], width=0.6)
axes[0].axvline(pit["pit_within_2"].mean(), color="#666", ls="--", lw=1)
axes[0].text(pit["pit_within_2"].mean() + 0.005, -0.55, "random model", fontsize=8, color="#666")
axes[0].set(title="PR-AUC (5 race-grouped folds)", ylabel="")
m = per_fold.groupby("model")[["Precision", "Recall", "F1"]].mean().loc[order]
m.plot.barh(ax=axes[1], color=["#257de0", "#00b894", "#f47230"], width=0.75)
axes[1].invert_yaxis(); axes[1].set(title="Precision, recall and F1 at each model's threshold", yticklabels=[], ylabel="")
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
savefig(fig, "04_e5_model_comparison"); plt.show()

# %% [markdown]
# ## 2. Precision–recall and ROC curves (out-of-fold predictions)

# %%
show = ["Logistic Regression + weights", "Random Forest + weights", "XGBoost + weights", "XGBoost + SMOTE"]
colors = ["#257de0", "#00b894", "#f47230", "#6a4ce2"]
y = oof["pit_within_2"].values
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for name, c in zip(show, colors):
    p = oof[f"proba_{name}"].values
    pr, rc, _ = precision_recall_curve(y, p)
    axes[0].plot(rc, pr, color=c, label=f"{name} (AP={average_precision_score(y, p):.3f})")
    fpr, tpr, _ = roc_curve(y, p)
    axes[1].plot(fpr, tpr, color=c, label=f"{name} (AUC={roc_auc_score(y, p):.3f})")
axes[0].axhline(y.mean(), color="#999", ls="--", lw=1, label=f"random ({y.mean():.3f})")
axes[1].plot([0, 1], [0, 1], color="#999", ls="--", lw=1)
axes[0].set(xlabel="Recall", ylabel="Precision", title="Precision–recall curve")
axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
for ax in axes:
    ax.legend(fontsize=7.5, loc="upper right" if ax is axes[0] else "lower right")
savefig(fig, "04_pr_roc_curves"); plt.show()

# %% [markdown]
# ## 3. Confusion matrix at the tuned threshold

# %%
p = oof["proba_XGBoost + tuned threshold"].values
thr = e5.set_index("model").loc["XGBoost + tuned threshold", "threshold"]
cm = confusion_matrix(y, (p >= thr).astype(int))
fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"wspace": 0.45})
ConfusionMatrixDisplay(cm, display_labels=["no stop", "stop ≤ 2 laps"]).plot(ax=axes[0], cmap="Blues", colorbar=False, values_format=",")
axes[0].set_title(f"Counts (threshold = {thr:.2f})")
ConfusionMatrixDisplay(cm / cm.sum(axis=1, keepdims=True), display_labels=["no stop", "stop ≤ 2 laps"]).plot(
    ax=axes[1], cmap="Blues", colorbar=False, values_format=".1%")
axes[1].set_title("Normalised by true class (row)")
for ax in axes: ax.grid(False)
savefig(fig, "04_confusion_matrix"); plt.show()

# %% [markdown]
# ## 4. Are the probabilities trustworthy? (calibration)
# Class weights and SMOTE push probabilities up on purpose, so their raw scores over-state the chance of a stop. The unweighted model should lie close to the diagonal.

# %%
fig, ax = plt.subplots(figsize=(5.5, 4.5))
for name, c in zip(["XGBoost (no handling)", "XGBoost + weights", "XGBoost + SMOTE"], ["#00b894", "#f47230", "#6a4ce2"]):
    fp, mp = calibration_curve(y, oof[f"proba_{name}"], n_bins=12, strategy="quantile")
    ax.plot(mp, fp, "o-", color=c, ms=4, label=name)
ax.plot([0, 1], [0, 1], color="#999", ls="--", lw=1)
ax.set(xlabel="Predicted probability", ylabel="Observed share of stops", title="Calibration (reliability) curve")
ax.legend(fontsize=8)
savefig(fig, "04_calibration"); plt.show()

# %% [markdown]
# ## 5. What drives a pit stop? (feature importance and SHAP)

# %%
import shap
pw = float((pit["pit_within_2"] == 0).sum() / pit["pit_within_2"].sum())
clf = models.make_classifiers(PIT_FEATURES, pw, params["pit"])["XGBoost + weights"]
clf.fit(pit[PIT_FEATURES], pit["pit_within_2"])
sample = pit.sample(4000, random_state=config.RANDOM_STATE)
sv = shap.TreeExplainer(clf)(sample[PIT_FEATURES])
plt.figure()
shap.summary_plot(sv.values, sample[PIT_FEATURES], show=False, max_display=14, plot_size=(8, 5.5))
plt.title("SHAP summary – pit-stop model (log-odds)", fontweight="bold")
savefig(plt.gcf(), "04_shap_summary"); plt.show()

# %% [markdown]
# ## 6. One race through the model's eyes (interactive)
# Predicted stop probability lap by lap for the top finishers of the 2026 Abu Dhabi Grand Prix (out-of-fold, so this race was not in the training data of the model that scored it). Markers show the real pit laps.

# %%
race_id = oof[oof["Season"] == 2026]["RaceId"].max()
r = oof[oof["RaceId"] == race_id]
drivers = pit[(pit["RaceId"] == race_id)].sort_values("LapNumber").groupby("Driver")["Position"].last().nsmallest(5).index
fig = go.Figure()
pal = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"]
for c, drv in zip(pal, drivers):
    d = r[r["Driver"] == drv]
    fig.add_trace(go.Scatter(x=d["LapNumber"], y=d["proba_XGBoost (no handling)"], mode="lines", name=drv,
                             line=dict(color=c, width=2)))
    st = d[d["pit_in"] == 1]
    fig.add_trace(go.Scatter(x=st["LapNumber"], y=st["proba_XGBoost (no handling)"], mode="markers", showlegend=False,
                             marker=dict(color=c, size=11, symbol="diamond", line=dict(color="white", width=2)),
                             hovertext=[f"{drv} pits" for _ in range(len(st))]))
fig.update_layout(template=PLOTLY_TEMPLATE, title="Predicted probability of a stop within 2 laps (diamonds = real stops)",
                  xaxis_title="Lap", yaxis_title="P(stop within 2 laps)", yaxis_range=[0, 1])
save_plotly(fig, "04_race_probability_timeline"); fig.show()

# %%
fig, ax = plt.subplots(figsize=(10, 3.8))
for c, drv in zip(pal, drivers):
    d = r[r["Driver"] == drv]
    ax.plot(d["LapNumber"], d["proba_XGBoost (no handling)"], color=c, label=drv)
    st = d[d["pit_in"] == 1]
    ax.scatter(st["LapNumber"], st["proba_XGBoost (no handling)"], color=c, s=60, marker="D", edgecolor="white", zorder=3)
ax.set(xlabel="Lap", ylabel="P(stop within 2 laps)", ylim=(0, 1),
       title="Pit-stop probability per lap, 2026 Abu Dhabi GP top 5 (diamonds = real stops)")
ax.legend(ncol=5, loc="upper left", fontsize=8)
savefig(fig, "04_race_probability_timeline"); plt.show()

# %% [markdown]
# ## 7. Performance by season
# Does the pit model also suffer from the regulation change? (Out-of-fold PR-AUC per season.)

# %%
by_season = oof.groupby("Season").apply(lambda g: pd.Series({
    "PR-AUC": average_precision_score(g["pit_within_2"], g["proba_XGBoost + weights"]),
    "ROC-AUC": roc_auc_score(g["pit_within_2"], g["proba_XGBoost + weights"]),
    "positive rate": g["pit_within_2"].mean()}), include_groups=False)
by_season.to_csv(RES / "e5_by_season.csv")
by_season.round(3)

# %% [markdown]
# ## Summary
# Plain accuracy is useless here: the unweighted model reaches ≈ 94 % accuracy while catching few stops (H3). PR-AUC separates the models clearly, the trees beat logistic regression, and the choice of threshold, not the resampling method, decides the precision/recall trade-off.
