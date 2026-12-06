# Predicting F1 Tyre Degradation and Pit Stops Across a Regulation Change

**…and simulating race strategy for Pirelli's higher-degradation 2027 tyres**

Machine Learning final project · Harsh Makadia · UNC Charlotte · December 2026
Python · pandas · scikit-learn · XGBoost · SHAP · FastF1 · matplotlib · seaborn · plotly

---

## The problem in one paragraph

In Formula 1 a car's tyres get slower every lap (**degradation**). To get fresh tyres a driver makes a **pit stop**, which costs about 20–25 seconds. Strategy (how many stops, when, on which tyre) is one of the biggest levers a team has on race day, and it is decided with models of how fast tyres degrade. In **2026** F1 introduced new cars (lighter, shorter, ≈50 % electric power) on **narrower Pirelli tyres**; teams ended up one-stopping most races. On **5 December 2026** Pirelli announced its **2027** tyres, built to degrade more so that races need more stops. This project uses **127,000 real race laps from 114 Grands Prix (2022–2026)** to answer three questions:

| | Research question | Experiments |
|---|---|---|
| **RQ1** | Can a degradation model trained on the old cars (2022–2025) predict tyre degradation on the 2026 cars? How much worse is it, and how many 2026 races does it need to recover? | E1–E4 |
| **RQ2** | From the state of a car on a lap, can we predict whether it pits within the next 2 laps? | E5 |
| **RQ3** | If 2027 tyres degrade 10–30 % more, how does the fastest strategy change, and where does a two-stop become optimal? | E6 |

## Key results

| | Result |
|---|---|
| Data | 126,967 raw laps → **90,265 clean laps** for degradation, **102,087 laps** for pit prediction (6 % positive) |
| Degradation, within era (E1) | XGBoost / Random Forest MAE **0.57 s**, R² 0.30–0.31, **24 % less error than the mean baseline**; Ridge only 12 % |
| Across the rule change (E2) | Error on 2026 rises **+7.7 %** (0.571 → 0.615 s), but skill vs baseline stays the same, and the old-era model **beats** a model trained only on 2026 (0.641 s) |
| Adaptation (E3) | Adding 2–12 races of 2026 to the old data does **not** reduce error further; a 2026-only model needs ≈12 races to get close |
| What makes it robust (ablation) | The **race-so-far degradation slope** feature: without it the model fails on 2026 (R² −0.08) |
| Unseen circuits (E4) | MAE 0.58–0.59 s (R² 0.27–0.29) on circuits left out completely |
| Pit stops (E5) | XGBoost **PR-AUC 0.34** (random = 0.06), ROC-AUC 0.86; with a tuned threshold it catches 56 % of stops at 34 % precision |
| 2026 race pace | Fresh SOFT tyres were only ≈0.05 s/lap faster than HARD in 2026 races (≈0.3–0.6 s in 2022–2025) |
| 2027 what-if (E6) | One-stop is fastest at 19/20 dry 2026 circuits; **+20 % degradation → 5 circuits, +30 % → 6 circuits switch to two stops**. If tyre *life* stays the same and only lap-time loss grows, only 2 switch: the lever is tyre life. |

> **Wording for 2027:** there is no 2027 race data. RQ3 is a scenario analysis ("if degradation rises by X %, the model implies Y"), not a prediction.

## Pipeline

```mermaid
flowchart LR
    A[FastF1 timing data<br/>via TracingInsights archive<br/>114 races, 127k laps] --> B[Cleaning<br/>9 rules + removal log]
    B --> C[Feature engineering<br/>fuel correction, deg_delta,<br/>race-so-far slope, traffic]
    C --> D[Task A: degradation<br/>Ridge / RF / XGBoost<br/>E1-E4 + ablation]
    C --> E[Task B: pit stop<br/>LogReg / RF / XGBoost<br/>weights, SMOTE, threshold - E5]
    D --> F[Task C: strategy simulator<br/>2026 validation +<br/>2027 multipliers - E6]
```

## Repository structure

```
f1-tyre-strategy-ml/
├── README.md
├── requirements.txt
├── src/
│   ├── config.py          # every tunable number: seasons, fuel, horizons, multipliers, colours
│   ├── data_loader.py     # download races (TracingInsights archive or FastF1 directly)
│   ├── cleaning.py        # 9 cleaning rules with a removal log
│   ├── features.py        # fuel correction, deg_delta, pit labels, all features
│   ├── splits.py          # GroupKFold by race, era split, adaptation splits, leave-one-circuit-out
│   ├── models.py          # model factories + hyper-parameter search spaces
│   ├── evaluate.py        # metrics (MAE/RMSE/R², PR-AUC, stops caught ...)
│   ├── experiments.py     # E1-E6, tuning, fuel sensitivity, ablation
│   ├── strategy_sim.py    # pit loss, compound offsets, race-strategy simulator
│   └── viz.py             # shared plot style
├── scripts/
│   ├── download_data.py   # python -m scripts.download_data
│   ├── run_all.py         # python -m scripts.run_all  (whole pipeline, ~8 min)
│   ├── build_notebooks.py # notebooks/py/*.py -> executed .ipynb
│   └── build_report.py    # reports/final_report.md -> PDF
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_preprocessing_eda.ipynb
│   ├── 03_degradation_models.ipynb   # E1-E4, ablation, SHAP
│   ├── 04_pit_stop_models.ipynb      # E5
│   ├── 05_strategy_2027.ipynb        # E6
│   └── py/                           # plain-text sources of the notebooks
├── data/                  # not committed (raw/, processed/)
└── reports/
    ├── figures/           # PNG figures (matplotlib/seaborn) + interactive/ (plotly HTML)
    ├── results/           # CSV table of every experiment
    ├── final_report.md    # report draft (source)
    └── final_report.pdf
```

## How to run

Python 3.10 or newer is required; Python 3.13 is recommended and tested.
First clone the repository and move into its root:

```bash
git clone https://github.com/harshmakadia19/f1-tyre-strategy-ml.git
cd f1-tyre-strategy-ml
```

Create and activate a virtual environment. On macOS/Linux:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
```

Then, with the environment activated, install and check dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

Download the race data and run the experiments:

```bash
python -m scripts.download_data    # ~5 min, writes data/raw/*.parquet
python -m scripts.run_all          # ~8 min on 4 cores, writes reports/results/*.csv
jupyter notebook notebooks/        # open 01 ... 05 (they read the cached results)
```

* Add `--retune` to `run_all` to repeat the hyper-parameter search.
* In each modelling notebook, set `RECOMPUTE = True` to re-run the experiments inside the notebook.
* To download with FastF1 directly instead of the archive, use `src.data_loader.load_race_fastf1(season, round)`.

### Troubleshooting

If `python -m scripts.download_data` reports `ModuleNotFoundError: No module
named 'scripts'`, run the command from the repository root and check that
`scripts/download_data.py` exists. If it is missing, check `git status` for an
unfinished rebase or an older/incomplete checkout, and switch to a complete
project revision before retrying. Use the activated virtual environment's
`python` executable; the commands above use `python -m pip` to keep package
installation tied to that same interpreter.

## Data

* **Source:** official F1 live-timing data decoded by the open-source **FastF1** library, downloaded from the **TracingInsights** public GitHub archive (which stores FastF1's output for every session). Race sessions only, 2022–2026.
* **Unit of analysis:** one lap by one driver. Fields: lap time, sectors, compound, tyre age, stint, pit in/out times, track status, position, weather.
* **Size:** 126,967 laps → 90,265 after cleaning (degradation) and 102,087 (pit-stop task); 17 and 22 features.

## Method highlights

* **Leakage-safe evaluation.** Laps are never split at random: every split keeps whole races, circuits or seasons together. Every pit-stop feature uses only information from before the decision.
* **Fuel correction.** `t_corr = t − 0.03 s/kg × fuel_kg / race_laps × laps_remaining` (110 kg until 2025, 70 kg in 2026), with a 0.02/0.04 s/kg sensitivity check.
* **Target.** `deg_delta` = fuel-corrected lap time minus the median of the first three clean laps of the same stint (removes car and track speed so 114 races can be pooled).
* **Race-so-far degradation slope.** For each lap, the degradation rate of the whole field on that compound, fitted only on laps already completed. It turned out to be what lets the model survive the regulation change.
* **Models.** Ridge, Random Forest, XGBoost (regression, MAE loss); Logistic Regression, Random Forest, XGBoost (classification) with class weights, SMOTE and threshold tuning compared. Hyper-parameters by `RandomizedSearchCV` with inner GroupKFold on 2022–2025 only.
* **Simulator.** Enumerates every legal 1–3 stop strategy using the learned degradation curves, measured pit-lane losses and fixed-effects compound pace offsets.

## Figures (selection)

| | |
|---|---|
| ![](reports/figures/02_deg_curves_by_era.png) | ![](reports/figures/03_e3_adaptation_curve.png) |
| ![](reports/figures/04_pr_roc_curves.png) | ![](reports/figures/05_strategy_heatmap.png) |

Interactive plotly versions are in `reports/figures/interactive/` (download and open in a browser).

## Limitations

* Lap times also depend on traffic, driver tyre-saving and battery management, which public timing data cannot see; this caps lap-level accuracy (see the noise-floor analysis in notebook 03).
* Compounds are labelled SOFT/MEDIUM/HARD per race; the actual Pirelli compound (C1–C5) differs between circuits and is not in the timing data.
* The simulator ignores safety cars, traffic and undercuts, so it favours fewer stops than teams actually make.

## References

See the reference list in [`reports/final_report.md`](reports/final_report.md).

## Acknowledgement

Race data: FastF1 and the TracingInsights archive. AI assistance: see the Acknowledgement section of the report.
