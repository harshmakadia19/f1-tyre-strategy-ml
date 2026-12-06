<div class="cover">
<div class="title">Predicting F1 Tyre Degradation and Pit Stops<br/>Across a Regulation Change</div>
<div class="subtitle">and Simulating Race Strategy for Pirelli's 2027 Tyres</div>
<div class="meta">
Harsh Makadia<br/>
Machine Learning, Final Project Report<br/>
College of Computing and Informatics<br/>
University of North Carolina at Charlotte<br/>
December 2026<br/><br/>
Code: github.com/harshmakadia19/f1-tyre-strategy-ml
</div>
</div>

# Predicting F1 Tyre Degradation and Pit Stops Across a Regulation Change

<div class="abstract">
<strong>Abstract.</strong> In Formula 1, race strategy comes down to one question: how fast are the tyres wearing out? In 2026 the sport switched to new cars on narrower tyres, and for 2027 Pirelli has announced tyres that are meant to wear faster. I collected 126,967 laps from 114 real races (2022 to 2026) and used them to do three things: predict how much time a tyre loses lap by lap, predict when a driver is about to pit, and simulate the best strategy under a range of 2027 scenarios. With validation that always keeps whole races apart, Random Forest and XGBoost cut the degradation error by 24% compared with a simple baseline, while a linear model managed only 12%. Moving from the old cars to the 2026 cars made the error 7.7% worse. Even so, a model trained on 2022 to 2025 still did better than one trained only on 2026. The feature that made this possible was a measure of how quickly tyres were degrading in the race so far. The pit-stop model reached a PR-AUC of 0.34, where random guessing gets 0.06. The simulator picks a one-stop at 19 of 20 circuits under 2026 conditions. With 20% more degradation, 5 circuits switch to two stops, mostly because the tyres would no longer last long enough for a one-stop.
</div>

## 1. Introduction

### 1.1 The problem

A Formula 1 race is about 305 km long, usually between 50 and 78 laps. The tyres lose a little grip every lap, so the car slowly gets slower. This is called **tyre degradation**. To get that speed back, a driver can come into the pits for a fresh set, but the trip through the pit lane costs about 20 to 25 seconds. So every dry race turns into a trade-off. Stopping more often means running on faster, fresher tyres, while stopping less often saves time in the pit lane. Which option wins depends on how quickly each tyre type (called a *compound*) wears out at that track on that day. Teams make these calls in real time using degradation and race models (Heilmeier et al., "Virtual Strategy Engineer"; Heilmeier et al., "Application of Monte Carlo Methods").

### 1.2 Why this is a good time to study it

F1 rewrote its technical rules for 2026. The new cars are 30 kg lighter, have a 200 mm shorter wheelbase and about 30% less downforce, use movable front and rear wings, and get roughly half their power from electrical energy ("FIA Unveils Formula 1 Regulations for 2026"). Pirelli kept the 18-inch wheels but made the tyres 25 mm narrower at the front and 30 mm narrower at the rear (Noble), and it dropped the softest compound, the C6 ("Pirelli Confirm 2026 Tyre Compounds"). In practice the new cars turned out to be easy on their tyres. Mercedes won the first two races of 2026 on one-stop strategies, and Pirelli was soon talking publicly about how to avoid a season full of one-stop races (Hardy and Karpov). Then, on 5 December 2026, Pirelli confirmed its 2027 range. It includes a new construction designed to create more heat and more *thermal* degradation, the return of the C6, and a second intermediate tyre (Lynch; Singh).

From a machine learning point of view, this is a real-world **distribution shift** (Quiñonero-Candela et al.). A model that learned from the 2022 to 2025 cars now has to make predictions for different cars on different tyres. I wanted to find out whether such a model breaks, and if it does, by how much. That question also matters in practice, because teams depend on these models every race weekend.

### 1.3 Research questions

* **RQ1:** Can a model trained on 2022 to 2025 predict lap-by-lap tyre degradation in 2026? How much worse does it get, and how many 2026 races does it need before it recovers?
* **RQ2:** Looking only at the state of a car on a given lap, can we predict whether the driver will pit within the next two laps?
* **RQ3:** If the 2027 tyres degrade 10 to 30% more than the 2026 tyres, how does the fastest strategy change, and at which circuits does a two-stop become the better choice?

Before running anything I wrote down four hypotheses. **H1:** the old model's error will rise clearly on 2026, and adding a few 2026 races will fix most of the drop. **H2:** tree-based models will beat a linear model. **H3:** pit stops are rare, so accuracy will be misleading and precision-recall metrics will be needed to compare models. **H4:** the simulator will pick one-stops at most 2026 circuits, and 20 to 30% more degradation will push several circuits to two stops.

Most F1 machine learning projects I found predict race winners or lap times, and they usually split laps at random within one era. This project is different in three ways. It tests models across an actual rule change, it uses only splits that keep whole races, circuits or seasons apart, and it applies the results to tyres that were announced on 5 December 2026 and have no race data yet.

## 2. Data

### 2.1 Where the data comes from

The lap timing data comes from **FastF1**, an open-source Python library (MIT licence) that reads the official Formula 1 live-timing feed (Schaefer et al.). FastF1 is an unofficial project and is not affiliated with Formula 1. I downloaded the data through the **TracingInsights** archive on GitHub (Apache 2.0 licence), which stores FastF1's output for every session (TracingInsights). The archive is quicker to download and gives exactly the same tables, and my code can also load races straight from FastF1. I used only **race sessions from 2022 to 2026**: 22, 22, 24, 24 and 22 races, which makes 114 in total. That includes the 2026 season finale in Abu Dhabi on 6 December 2026. The data is used here only for non-commercial academic work.

Each row is **one lap driven by one driver**. The raw table has 126,967 laps and 33 columns, including:

* lap time and sector times
* tyre compound (SOFT, MEDIUM or HARD in the dry, INTERMEDIATE or WET in the rain), tyre age in laps, and stint number
* the times the car entered and left the pit lane
* track status (green, yellow flag, safety car, virtual safety car, red flag)
* race position and the time each lap ended
* air temperature, track temperature, humidity and rainfall during the lap

This is well above the course minimum of about 10,000 samples and 5 features.

![Figure 1. Raw race laps per season.](figures/01_laps_per_season.png){width=58%}

### 2.2 Cleaning

A lap time only tells you about the tyres if nothing else slowed the car down. I applied nine cleaning rules in order and logged how many laps each one removed (Table 1). The biggest removals come from wet races, safety-car periods and the slow laps into and out of the pits.

: Table 1. Cleaning rules and laps removed (degradation task).

| Rule | Removed | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|---:|
| Raw laps |  | 23,577 | 24,422 | 26,606 | 26,692 | 25,670 |
| 1. Wet race (over 5% of laps on wet-weather tyres) | 15,204 | 3,763 | 2,858 | 3,368 | 2,632 | 2,583 |
| 2. Wet-weather tyre or rain on this lap | 1,529 | 683 | 147 | 20 | 481 | 198 |
| 3. Lap 1 (standing start) | 1,981 | 338 | 398 | 419 | 400 | 426 |
| 4. Lap into or out of the pits | 6,910 | 1,297 | 1,478 | 1,349 | 1,304 | 1,482 |
| 5. Yellow flag, safety car, VSC or red flag | 8,191 | 2,062 | 1,364 | 1,008 | 1,480 | 2,277 |
| 6. Missing lap time or tyre data | 227 | 74 | 2 | 0 | 0 | 151 |
| 7. Inaccurate, deleted or filled-in lap | 1,381 | 200 | 347 | 262 | 260 | 312 |
| 8. Slower than 107% of the stint median | 102 | 20 | 40 | 24 | 4 | 14 |
| 9. Stint with fewer than 6 clean laps | 1,177 | 232 | 280 | 266 | 249 | 150 |
| **Clean laps kept** | **90,265** | 14,908 | 17,508 | 19,890 | 19,882 | 18,077 |

### 2.3 Correcting for fuel

Cars start the race with a full tank, get lighter as they burn fuel, and therefore get faster. That effect hides some of the tyre degradation. A common rule of thumb is that each kilogram of fuel costs about 0.03 seconds per lap. Race fuel was capped at 110 kg until 2025 and about 70 kg in 2026 (Partridge), so the penalty per lap of fuel still in the tank is

$$k = 0.03\,\tfrac{\text{s}}{\text{kg}} \times \frac{\text{race fuel (kg)}}{N_{\text{laps}}}, \qquad t^{\text{corr}}_{\ell} = t_{\ell} - k\,(N_{\text{laps}} - \ell)$$

Here $t_\ell$ is the time of lap $\ell$ and $N_{\text{laps}}$ is the race length. After this correction every lap looks as if it had been driven with the same (empty) tank. You can see the effect in Figure 2: once fuel is accounted for, lap times clearly rise during each stint. Because 0.03 s/kg is only an estimate, I re-ran the main experiments with 0.02 and 0.04 s/kg (Section 4.6).

![Figure 2. Raw and fuel-corrected lap times for one driver in the 2025 Bahrain Grand Prix. Gaps in the lines are pit laps and safety-car laps that were removed by the cleaning rules.](figures/02_fuel_correction.png){width=88%}

### 2.4 What the models predict

**Degradation (regression).** Lap times range from about 70 to 110 seconds depending on the track, and some cars are more than a second faster than others. To put every race on the same scale, I compare each lap to the start of its own stint:

$$\text{deg\_delta}_{\ell} = t^{\text{corr}}_{\ell} - \operatorname{median}\big(t^{\text{corr}} \text{ of the first three clean laps of the stint}\big)$$

A value of +0.8 means that lap was 0.8 seconds slower than the same driver was on the same tyres when they were fresh.

**Pit stop (classification).** The label $\text{pit\_within\_2}_\ell$ is 1 if the driver enters the pit lane on lap $\ell$ or on the next lap. This table includes every racing lap of the dry races, including safety-car laps, because many stops happen under a safety car. I left out lap 1, out-laps, the last two laps of the race, and red-flag laps, since every car goes into the pit lane during a red flag and that isn't a strategic stop. A pit entry on a driver's last lap is a retirement, not a stop, so I don't count it either. The table has 102,087 laps, and 6.1% of them are positive.

### 2.5 Features

: Table 2. The 17 features used by the degradation models.

| Feature | What it means |
|---|---|
| tyre_life, stint_lap | laps on this set of tyres (including earlier sessions) and laps since this stint began |
| compound_hardness | SOFT = 0, MEDIUM = 1, HARD = 2 |
| fresh_tyre, stint_number | new or used set; first, second or third set of the race |
| track_temp, air_temp, humidity | weather during the lap |
| race_progress, laps_remaining, total_laps | how far into the race we are |
| lap_time_ref | a typical lap time for the race, a stand-in for track length that still works on a new circuit |
| gap_ahead, in_traffic, position | seconds behind the car in front (under 1 s means "dirty air") and race position |
| era_2026 | 1 for 2026 laps, 0 otherwise |
| field_slope | how fast the whole field's tyres on this compound have been degrading **so far in this race** |

The last feature needs a short explanation because it turned out to be the most important one. For every lap, I take all clean laps on the same compound that were completed *before* that lap and fit a straight line of deg_delta against stint lap. The slope, $b = \operatorname{cov}(x,y)/\operatorname{var}(x)$, says how many seconds per lap the tyres are losing today. Strategists on the pit wall can see exactly this kind of information during a race, and it captures things that are hard to measure in advance, such as the track surface or which compounds Pirelli brought to that race. When fewer than 30 laps are available, I use all compounds together. At the very start of a race the value is simply missing.

The pit-stop model has 22 features. It uses the tyre and race features above plus a few more: the driver's own degradation slope over their last five laps, how much slower they are than their best lap of the stint, whether they have already used the second compound the rules require, whether a safety car is out, how many rivals pitted on the last lap and over the last three laps, and what share of the field has already stopped. **Every pit-stop feature comes from the previous lap**, so the slow lap into the pits can never leak into its own prediction (Kaufman et al.).

**Encoding and scaling.** The tree models use the values as they are. For Ridge and Logistic Regression, I one-hot encoded the compound, filled missing values with the training median, and standardised every number as $z = (x-\mu)/\sigma$. I fitted the mean and standard deviation on the training folds only, inside a scikit-learn pipeline (Pedregosa et al.), so no information from the test races could leak in.

### 2.6 Exploring the data

Figure 3 is the most important plot in the project. In 2022 to 2025, the SOFT tyre clearly wears out fastest. In 2026, all three compounds lose time at a similar and lower rate. When I fit a line to every stint (Figure 4), the median degradation rate drops from 0.088 s/lap (SOFT), 0.063 (MEDIUM) and 0.050 (HARD) in the old era to about 0.035 s/lap for every compound in 2026.

![Figure 3. Average degradation curve by compound, 2022 to 2025 compared with 2026 (shaded: 95% confidence interval).](figures/02_deg_curves_by_era.png)

![Figure 4. Degradation rate of every stint (slope of deg_delta against stint lap).](figures/02_stint_slopes.png){width=72%}

Strategy changed along with the tyres. Among drivers who finished dry races, the share who stopped only once went from about a third in 2022 and 2023 to between 42% and 53% in 2024 to 2026. The race winner one-stopped in 60% of dry 2026 races, compared with 33% in 2022 (Figure 5). Pirelli has said that close to three-quarters of 2026 races were one-stoppers (Singh). My count is lower because I only include dry races and I count the winner's actual stops, but the direction is the same. A regression of lap time on compound (Section 3.4) helps explain the shift. A fresh SOFT tyre was 0.17 to 0.60 seconds per lap faster than a HARD in 2022 to 2025 races, but only 0.05 seconds faster in 2026 (Figure 6). With a gap that small, an extra stop rarely pays for itself.

![Figure 5. Number of pit stops per finisher in dry races. Tyre changes during a red-flag stoppage are not counted.](figures/02_stops_per_season.png){width=74%}

![Figure 6. Race pace of a fresh SOFT and MEDIUM tyre compared with a fresh HARD, by season.](figures/02_compound_offsets.png){width=70%}

A few other things stood out (the plots are in notebook 02):

* Track temperature is only weakly related to how fast a stint degrades (correlation 0.02 in 2022 to 2025 and 0.19 in 2026).
* The change from 2025 to 2026 is very different from one circuit to the next.
* Most pit stops happen between 30% and 60% of race distance.
* tyre_life and stint_lap are almost the same thing (Spearman correlation 0.99), which is one reason I used a penalised linear model.
* Only 6.1% of laps are labelled as "pits within two laps" (Figure 7).

![Figure 7. Class balance of the pit-stop label, and where in the race stops happen.](figures/02_pit_balance_and_timing.png)

## 3. Methods

### 3.1 Degradation models

**Mean baseline.** This just predicts the average deg_delta from the training data. Any model worth using has to beat it.

**Ridge regression** (Hoerl and Kennard). This fits a straight-line model $\hat y = \beta_0 + \mathbf{x}^\top\boldsymbol\beta$ by minimising

$$\sum_{i}\big(y_i - \beta_0 - \mathbf{x}_i^\top\boldsymbol\beta\big)^2 + \alpha\lVert\boldsymbol\beta\rVert_2^2$$

I chose it as the interpretable baseline, because each coefficient reads directly as "seconds per unit of this feature". The penalty term $\alpha$ keeps the coefficients stable when features are highly correlated, as tyre_life and stint_lap are. Its weakness is that it can only draw straight lines. It cannot capture a tyre that holds on for 20 laps and then falls off a "cliff", and it cannot capture effects that depend on two features at once, such as soft tyres on a hot track.

**Random Forest** (Breiman). This averages many decision trees,

$$\hat y(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x})$$

Each tree is trained on a random resample of the laps and only looks at a random subset of features at each split. I chose it because degradation is non-linear and depends on combinations of compound, age, temperature and traffic, and trees learn those combinations on their own. Averaging hundreds of different trees also makes it robust to the noisy laps that race data is full of.

**XGBoost** (Chen and Guestrin). This builds trees one after another, with each new tree correcting the mistakes of the ones before it:

$$\hat y^{(m)}(\mathbf{x}) = \hat y^{(m-1)}(\mathbf{x}) + \eta\, f_m(\mathbf{x}), \qquad \mathcal{L} = \sum_i \ell(y_i,\hat y_i) + \sum_m\Big(\gamma T_m + \tfrac{\lambda}{2}\lVert w_m\rVert^2\Big)$$

$\eta$ is the learning rate, and $T_m$ and $w_m$ are the number of leaves and the leaf values of tree $m$. I used absolute error, $\ell = |y-\hat y|$, as the loss, because lap times have occasional big outliers (for example, a lap stuck behind a slower car). I chose XGBoost because gradient-boosted trees are usually among the best models for tabular data (Grinsztajn et al.), they handle missing values on their own, and they work well with SHAP explanations.

### 3.2 Pit-stop models

**Logistic Regression** predicts the probability of a stop as

$$p(\mathbf{x}) = \sigma(\beta_0 + \mathbf{x}^\top\boldsymbol\beta) = \frac{1}{1+e^{-(\beta_0+\mathbf{x}^\top\boldsymbol\beta)}}$$

and is fitted by minimising the weighted log-loss $-\sum_i w_{y_i}[y_i\log p_i + (1-y_i)\log(1-p_i)]$. It is the standard, interpretable baseline for a yes/no outcome.

**Random Forest** and **XGBoost** classifiers work the same way as in Section 3.1. Pit decisions follow sharp rules that trees handle well. Nobody stops in the last couple of laps. Almost everyone who hasn't stopped yet comes in when the safety car appears. And every driver has to use a second compound at some point.

Because only 6% of laps are positive, I compared four ways of handling the **class imbalance**:

1. **No handling:** plain XGBoost with a 0.5 threshold.
2. **Class weights:** mistakes on positive laps cost about $n_0/n_1 \approx 15$ times more.
3. **SMOTE** (Chawla et al.): creates synthetic positive laps along the line between a real positive lap and one of its nearest positive neighbours, $\mathbf{x}_{\text{new}} = \mathbf{x}_i + u(\mathbf{x}_{nn}-\mathbf{x}_i)$ with $u$ drawn uniformly between 0 and 1. It is applied to training folds only.
4. **Tuned threshold:** the class-weighted XGBoost, but with the decision threshold picked to maximise $F_1$ on validation races held out *inside* each training fold.

### 3.3 How I evaluated the models

Two laps from the same stint are almost identical. If laps are split at random, near-copies end up in both the training and test sets and the scores look far better than they really are (Roberts et al.). So every experiment keeps whole races, circuits or seasons together (Table 3). I tuned hyper-parameters with RandomizedSearchCV (12 random settings, 3-fold GroupKFold by race) **on 2022 to 2025 data only**, so the 2026 test data never influenced any modelling choice.

: Table 3. Experiments.

| ID | Experiment | Training data | Test data | Question |
|---|---|---|---|---|
| E1 | Within one era | 2022–2025, 5 folds grouped by race | held-out races | baseline accuracy |
| E2 | Across the rule change | 2022–2025 | all dry 2026 races | RQ1, H1 |
| E3 | Adaptation curve | 2022–2025 plus first N races of 2026 (N = 0, 2, 4, 8, 12), and first N only | 2026 races 13–22 | RQ1 |
| E4 | New circuits | all circuits but one, all seasons | the held-out circuit | generalisation |
| E5 | Pit stops | 5 folds grouped by race, 2022–2026 | held-out races | RQ2, H3 |
| E6 | Strategy simulation | final degradation model | 20 dry 2026 circuits × 4 scenarios | RQ3, H4 |

For regression I report the mean absolute error, $\text{MAE} = \frac1n\sum|y_i-\hat y_i|$ (the main metric, in seconds), as well as $\text{RMSE} = \sqrt{\frac1n\sum(y_i-\hat y_i)^2}$, $R^2 = 1-\sum(y_i-\hat y_i)^2/\sum(y_i-\bar y)^2$, and a skill score, $1-\text{MAE}_{\text{model}}/\text{MAE}_{\text{baseline}}$. For classification I report precision $TP/(TP+FP)$, recall $TP/(TP+FN)$, $F_1 = 2PR/(P+R)$, ROC-AUC, and **PR-AUC**. PR-AUC is the main metric because it is the most informative one when the positive class is rare (Saito and Rehmsmeier). I also report two practical numbers: the share of real stops the model warned about on the pit lap or the lap before ("stops caught"), and the number of false alarms per race. To explain the models I use SHAP values (Lundberg and Lee), which split each prediction into contributions from each feature, $\hat y(\mathbf{x}) = \phi_0 + \sum_j\phi_j(\mathbf{x})$.

### 3.4 The strategy simulator

A strategy is a list of stints: compound $c_k$ driven for $L_k$ laps, with the stint lengths adding up to the race length $N$. Leaving out the parts that are the same for every strategy, its race time is

$$T = \sum_{k=1}^{K}\Big[L_k\,\delta(c_k) + m\sum_{a=1}^{L_k}\widehat{\text{deg}}(c_k, a, s_k, k)\Big] + (K-1)\,P$$

* $\widehat{\text{deg}}$ is the degradation predicted by the XGBoost model for tyre age $a$ in a stint that starts on lap $s_k$. For the simulator I refitted it on all seasons with a constraint that predicted degradation can never go down as the tyre gets older.
* $m$ is the degradation multiplier: 1.0 means 2026 conditions, and 1.1, 1.2 and 1.3 are the 2027 scenarios.
* $P$ is the time lost in the pit lane, measured at each circuit from 2026 green-flag stops as in-lap + out-lap − 2 × the driver's normal lap. It ranges from 19 to 32 seconds.
* $\delta(c)$ is how much faster or slower a fresh compound is than a fresh HARD, estimated from each race's laps with a fixed-effects regression:

$$t^{\text{corr}}_{i\ell} = \alpha_i + \delta_S[\text{SOFT}] + \delta_M[\text{MEDIUM}] + \textstyle\sum_c \beta_c\,\text{stint\_lap}\,[c] + \gamma\ell + \varepsilon$$

Each driver gets their own intercept $\alpha_i$, which removes the difference in car speed. Per-race estimates are pulled towards the 2026 average using $(n\hat\delta_{\text{race}} + 200\hat\delta_{\text{all}})/(n+200)$, where $n$ is the number of laps on that compound.

A strategy is legal if it has one to three stops, uses at least two different dry compounds, and every stint lasts at least 8 laps and no longer than the longest realistic 2026 stint for that compound (the 95th percentile: HARD 46, MEDIUM 37, SOFT 32 laps). In the main scenario that maximum shrinks to $L_{\max}/m$, on the assumption that tyres which wear faster also last fewer laps. A second run keeps the maximum fixed so I can separate the two effects. The simulator tries every legal strategy and keeps the fastest.

## 4. Results

### 4.1 E1: How well do the models work within one era? (H2)

: Table 4. E1 results, 5 folds grouped by race, 2022–2025 (mean ± standard deviation across folds).

| Model | MAE (s) | RMSE (s) | R² | Skill vs baseline |
|---|---:|---:|---:|---:|
| Mean baseline | 0.751 ± 0.087 | 1.016 | −0.02 | |
| Ridge | 0.664 ± 0.080 | 0.940 | 0.13 | 11.6% |
| Random Forest | **0.568 ± 0.075** | **0.834** | **0.31** | **24.4%** |
| XGBoost | 0.571 ± 0.071 | 0.840 | 0.30 | 24.0% |

Both tree models remove about a quarter of the baseline's error, twice as much as Ridge (Figure 8). This supports **H2**: degradation is non-linear, and it depends on combinations of features that a straight line can't represent. Random Forest and XGBoost are essentially tied once you account for the variation between folds. The errors grow as tyres get older, which is where cliffs happen and where there is less data.

![Figure 8. E1 results for each model across the five race-grouped folds.](figures/03_e1_model_comparison.png)

**How good could it possibly get?** An R² of 0.3 may look low, so I estimated how much of the error is pure noise. Two consecutive laps on the same tyres differ because of traffic, a driver lifting off to save the tyres, how the battery is being used, and small mistakes. If that variation is random from lap to lap, it can be estimated as $\operatorname{mean}|t_\ell - t_{\ell-1}|/\sqrt2$, which comes out at 0.28 seconds. Even an imaginary "oracle" that knew the true trend of every single stint would still have an error of 0.35 seconds. My models, at 0.57 seconds, cover about half the distance between the baseline (0.75) and that oracle. The rest comes from how individual drivers and cars behave in each stint, which none of the available data can tell you ahead of time.

### 4.2 E2 and E3: What happens when the rules change? (RQ1, H1)

: Table 5. E2: models trained on 2022–2025 and tested on all dry 2026 races, compared with models trained and tested inside 2026.

| Model | E1 MAE | E2 MAE (2026) | Change | E2 R² | Trained on 2026 only |
|---|---:|---:|---:|---:|---:|
| Mean baseline | 0.751 | 0.809 | +7.7% | −0.05 | 0.777 |
| Ridge | 0.664 | 0.703 | +5.9% | 0.18 | 0.722 |
| Random Forest | 0.568 | 0.618 | +8.8% | 0.32 | 0.650 |
| XGBoost | 0.571 | 0.615 | +7.7% | 0.32 | 0.641 |

The error does go up on 2026, by 7.7% for XGBoost (Figure 9), so the first part of **H1** is partly right. Three things change how I read that, though. First, the baseline's error goes up by exactly the same 7.7%. That means 2026 laps are just noisier, and the model's advantage over the baseline (24%) hasn't changed. Second, the model trained on the old cars actually does *better* on 2026 than a model trained on 2026 data (0.615 vs 0.641 seconds), because four seasons of data outweigh the mismatch. Third, the predicted degradation curves for late-2026 races line up closely with the real ones for all three compounds (Figure 10).

![Figure 9. E2: error on held-out 2022–2025 races compared with error on 2026 races.](figures/03_e2_cross_regulation.png){width=76%}

![Figure 10. Real and predicted average degradation on 2026 races 13–22.](figures/03_e2_pred_vs_actual_curves_2026.png)

E3 answers the second half of RQ1 (Figure 11). Adding the first 2, 4, 8 or 12 races of 2026 to the old data barely changes the error on races 13 to 22 (XGBoost stays between 0.554 and 0.563 seconds). So the second part of **H1**, that a few new races would recover most of a big drop, isn't supported, because there was no big drop to recover. Training on 2026 alone is much worse when only a few races are available (XGBoost 0.68 seconds after 2 races, Ridge 1.32 seconds), and it only gets close to the combined model after 12 races (0.605 seconds).

![Figure 11. E3: solid lines use 2022–2025 plus the first N races of 2026; dotted lines use only the first N races of 2026.](figures/03_e3_adaptation_curve.png)

**Why does the old model hold up? An ablation test.** In Table 6, I removed groups of features one at a time. Without the race-so-far slope, the model trained on 2022 to 2025 gets a *negative* R² on 2026 (−0.08), meaning it is worse than just predicting the average. The same happens when only tyre features are kept. Features like tyre age, compound and temperature describe how the *old* tyres behaved. The race-so-far slope measures the *new* tyres directly, so the model can adjust during each race. I think this is the main answer to RQ1: **a model built only on fixed tyre features breaks across the rule change, but a model that also watches the race as it happens does not.** Weather features add almost nothing, and traffic features help a little.

: Table 6. Feature ablation (XGBoost).

| Features used | Count | E1 MAE | E2 MAE | E2 R² |
|---|---:|---:|---:|---:|
| All features | 17 | 0.571 | 0.615 | 0.32 |
| Without race-so-far slope | 16 | 0.681 | 0.772 | −0.08 |
| Without weather | 14 | 0.565 | 0.613 | 0.32 |
| Without traffic | 14 | 0.581 | 0.620 | 0.29 |
| Tyre features only | 5 | 0.678 | 0.786 | −0.07 |

![Figure 12. Feature ablation: error with groups of features removed.](figures/03_ablation.png){width=80%}

### 4.3 E4: Circuits the model has never seen

When every lap from one circuit is held out, XGBoost gets an MAE of 0.587 seconds (R² 0.27) and Random Forest gets 0.581 seconds (R² 0.29). The baseline gets 0.769 and Ridge 0.685. That is close to the E1 numbers, again because the race-so-far slope tells the model about the new track once the race is under way. The hardest circuits are street tracks: Monaco (1.49 seconds), the new Madrid street circuit that joined the calendar in 2026 (0.77), and Singapore, Las Vegas and Jeddah (0.67 to 0.70).

### 4.4 What the model learned

The SHAP summary (Figure 13) puts the race-so-far slope at the top by a wide margin (average impact 0.34 seconds). Next come stint_lap (0.16 seconds), race position, tyre_life, stint number and the gap to the car in front. Older tyres push the prediction up, and they push it up more when the field's tyres are degrading quickly that day. A smaller gap to the car ahead also means more predicted degradation (the correlation between the gap and its SHAP value is −0.59), which fits the idea that following closely in "dirty air" overheats the tyres. Weather and the 2026 flag barely matter, which agrees with the ablation.

![Figure 13. SHAP summary for the XGBoost degradation model. Each dot is one lap; colour shows the feature value.](figures/03_shap_summary.png){width=78%}

### 4.5 E5: Predicting pit stops (RQ2, H3)

: Table 7. E5 results, 5 folds grouped by race, 2022–2026. A random model has a PR-AUC of 0.061.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy | Stops caught | False alarms per race |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost, no handling | **0.344** | **0.856** | 0.585 | 0.103 | 0.174 | **0.940** | 17% | 5 |
| XGBoost, tuned threshold | 0.343 | 0.856 | 0.335 | 0.450 | **0.383** | 0.911 | 56% | 56 |
| XGBoost, class weights | 0.343 | 0.856 | 0.188 | 0.777 | 0.303 | 0.781 | 85% | 210 |
| XGBoost, SMOTE | 0.322 | 0.849 | 0.381 | 0.311 | 0.340 | 0.926 | 42% | 33 |
| Random Forest, class weights | 0.312 | 0.852 | 0.280 | 0.544 | 0.369 | 0.886 | 64% | 88 |
| Logistic Regression, class weights | 0.274 | 0.821 | 0.167 | 0.734 | 0.271 | 0.758 | 83% | 231 |

**H3 is confirmed.** The XGBoost model with no imbalance handling has the highest accuracy (94.0%), yet it catches only 17% of stops. A model that *never* predicted a stop would score 93.9%. PR-AUC does separate the models: XGBoost reaches 0.34, about 5.6 times the random level, compared with 0.31 for Random Forest and 0.27 for Logistic Regression (Figure 14). Class weights and threshold tuning leave the ranking quality unchanged (the PR-AUC is the same). They only move the model to a different point on the same precision-recall curve. SMOTE slightly *lowers* the PR-AUC, I think because synthetic laps blur sharp rules such as "nobody pits on the last laps". The tuned threshold gives the best F1 (0.38): it flags 56% of stops within the two-lap window, and about one in three of its alarms is correct (Figure 15). Class weights also push the probabilities too high (see the calibration plot in notebook 04), so if you need the probabilities themselves, the unweighted model is the better choice.

According to SHAP, the strongest signs that a stop is coming are tyre age, compound, whether the second compound has been used yet, how much pace the driver has lost compared with their best lap of the stint, a safety car, how far into the race it is, and rivals pitting on the previous laps.

![Figure 14. Precision-recall and ROC curves (out-of-fold predictions).](figures/04_pr_roc_curves.png)

![Figure 15. Confusion matrix of XGBoost with the tuned threshold.](figures/04_confusion_matrix.png){width=78%}

PR-AUC also drops from season to season, from 0.38 in 2022 to 0.30 in 2026. Pit stops have become harder to predict as strategies have spread out, which is a second, smaller sign of the rule change.

### 4.6 How much does the fuel assumption matter?

: Table 8. Results with different values for the fuel effect.

| Fuel effect (s per kg) | E1 MAE | E2 MAE | Average degradation (s per lap) |
|---|---:|---:|---:|
| 0.02 | 0.570 | 0.618 | 0.003 |
| 0.03 | 0.571 | 0.615 | 0.018 |
| 0.04 | 0.573 | 0.613 | 0.034 |

The model errors hardly change, because the fuel term is close to a straight line in lap number and the models can absorb it. The *absolute* amount of degradation, though, depends heavily on this choice: the average slope changes ten-fold between 0.02 and 0.04 s/kg. That means comparisons between compounds, eras and circuits hold up, but any "seconds per lap" figure carries this uncertainty.

### 4.7 E6: Strategy simulation and the 2027 scenarios (RQ3, H4)

**Checking against 2026.** Under 2026 conditions ($m$ = 1.0), the simulator picks a one-stop at 19 of 20 dry circuits (Monaco is the exception at two stops). It matches the winner's actual number of stops in 60% of races (12 of 20). Every miss goes the same way: in real life the teams stopped more often, for example twice in Austria, Britain, Azerbaijan, Qatar and Abu Dhabi. The simulator leaves out safety cars (which make stops cheap), the undercut, and the extra speed drivers find on fresh tyres, and all of those push teams towards more stops. The first part of **H4** holds: one-stops dominate, just as they did in 2026.

**2027 scenarios.** As degradation goes up, the number of circuits where two stops is fastest rises from 1 (2026 conditions) to 2 (+10%), 5 (+20%) and 6 (+30%) out of 20 (Figure 16). Austria flips first at +10%. The Netherlands, Hungary and Mexico City follow at +20%, and Canada at +30%. The second part of **H4** holds for this scenario.

![Figure 16. Fastest number of stops (left) and time advantage of a two-stop over a one-stop (right), per circuit and degradation multiplier. Grey cells: a one-stop is no longer possible.](figures/05_strategy_heatmap.png)

**What actually makes strategies flip?** When I keep the maximum stint length at 2026 values and only make each lap slower, just 2 of 20 circuits switch, even at +30% (Figure 17). The average advantage of a one-stop only shrinks from 17.2 to 15.8 seconds. That amount of extra degradation is simply too small to pay for a 20 to 25 second pit stop. The switches happen because the tyres would no longer *last* long enough for a one-stop. Figure 18 shows the same thing circuit by circuit. Most circuits only flip somewhere between +35% and +60%, and almost always because a one-stop becomes impossible, not because it becomes slower. With tyre life held fixed, only Monaco, Austria and Hungary (at +95%) ever switch before +100%. For Pirelli's goal, this suggests that how many laps a tyre can last matters more than how quickly it fades.

![Figure 17. Number of circuits where two or more stops is fastest, when tyre life shrinks with the multiplier and when it stays fixed.](figures/05_caps_sensitivity.png){width=66%}

![Figure 18. How much extra degradation it takes before a one-stop stops being the best strategy at each circuit.](figures/05_break_even.png){width=80%}

### 4.8 Did the models behave as expected?

* **Trees vs linear (H2):** yes. Ridge can't model the tyre cliff or the way tyre age interacts with the race-so-far slope.
* **Rule change (H1):** the effect was smaller than I expected. The 2026 cars wear their tyres less and more evenly across compounds, but a model that measures degradation during the race adjusts automatically. The model that really fails is one built only on fixed, pre-race features, which ends up worse than the baseline on 2026.
* **Pit stops (H3):** yes. Accuracy is meaningless here, and the choice of threshold matters more than resampling.
* **Simulator (H4):** right in direction (one-stops dominate), but it consistently picks too few stops.

**Where the models struggle.** Long stints of over 30 laps and the SOFT tyre, where degradation turns non-linear and data is thin. The first laps of a race, before the race-so-far slope exists. And street circuits.

**What I would add next.**

1. The actual Pirelli compound (C1 to C5) for each race, since "SOFT" means a different tyre at different tracks.
2. A sequence model (GRU or LSTM) that reads the laps of a stint in order.
3. Driver and team effects, since some drivers and cars are kinder to their tyres than others.
4. A simulator that includes random safety cars and traffic (Heilmeier et al., "Application of Monte Carlo Methods").
5. Tyre temperature and energy-deployment data, which teams have and the public doesn't.
6. Re-fitting everything once 2027 pre-season testing data is available.

## 5. Conclusions

I built a full machine learning pipeline on about 90,000 clean laps from five F1 seasons, using validation that never mixes laps from the same race between training and testing. The tree models predict lap-by-lap tyre degradation about 24% better than a simple baseline and twice as well as a linear model. Roughly half of the remaining error is lap-to-lap noise that public data can't explain. Across the 2026 rule change the error went up by 7.7%. Even so, a model trained on the old cars still beat one trained on the new cars, thanks to a feature that tracks degradation as the race unfolds. Without that feature, the model breaks. Pit stops within the next two laps can be predicted much better than chance (PR-AUC 0.34 compared with 0.06), and picking the right decision threshold matters more than resampling. Finally, the strategy simulator reproduces 2026's one-stop pattern. It suggests that for the 2027 tyres to create more multi-stop races, they will need to last fewer laps, not just lose a bit more pace each lap. If tyre life shrinks along with a 20 to 30% rise in degradation, 5 to 6 of the 20 circuits switch to two stops.

**What I learned.** The biggest lesson was how easy it is to fool yourself with the wrong validation. My first random splits looked great, and they were wrong, because laps from the same stint are almost copies of each other. Grouping by race fixed that. I also learned to build features that only use information available at the moment of prediction, which is harder than it sounds once you start shifting values lap by lap. The pit-stop task showed me why accuracy can be a useless metric on imbalanced data and what PR-AUC actually measures. Working across the 2026 rule change gave me a concrete feel for distribution shift and how to test for it. SHAP and the ablation test taught me to ask *why* a model works, not just *whether* it works. And honestly, cleaning the data and defining a sensible target mattered far more than the choice between Random Forest and XGBoost.

## References

<div class="refs">

Breiman, Leo. "Random Forests." *Machine Learning*, vol. 45, no. 1, 2001, pp. 5–32.

Chawla, Nitesh V., et al. "SMOTE: Synthetic Minority Over-sampling Technique." *Journal of Artificial Intelligence Research*, vol. 16, 2002, pp. 321–357.

Chen, Tianqi, and Carlos Guestrin. "XGBoost: A Scalable Tree Boosting System." *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2016, pp. 785–794.

"FIA Unveils Formula 1 Regulations for 2026 and Beyond Featuring More Agile Cars and Active Aerodynamics." *Formula1.com*, 6 June 2024, www.formula1.com/en/latest/article/fia-unveils-formula-1-regulations-for-2026-and-beyond-featuring-more-agile.75qJiYOHXgeJqsVQtDr2UB. Accessed 6 Dec. 2026.

Grinsztajn, Léo, et al. "Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?" *Advances in Neural Information Processing Systems*, vol. 35, 2022.

Hardy, Ed, and Oleg Karpov. "Pirelli's Plan to Combat Continuous One-Stop Races in F1 2026." *Motorsport.com*, 24 Mar. 2026, www.motorsport.com/f1/news/pirellis-plan-to-combat-continuous-one-stop-races-in-f1-2026/10807616/. Accessed 6 Dec. 2026.

Heilmeier, Alexander, et al. "Application of Monte Carlo Methods to Consider Probabilistic Effects in a Race Simulation for Circuit Motorsport." *Applied Sciences*, vol. 10, no. 12, 2020, p. 4229.

Heilmeier, Alexander, et al. "Virtual Strategy Engineer: Using Artificial Neural Networks for Making Race Strategy Decisions in Circuit Motorsport." *Applied Sciences*, vol. 10, no. 21, 2020, p. 7805.

Hoerl, Arthur E., and Robert W. Kennard. "Ridge Regression: Biased Estimation for Nonorthogonal Problems." *Technometrics*, vol. 12, no. 1, 1970, pp. 55–67.

Kaufman, Shachar, et al. "Leakage in Data Mining: Formulation, Detection, and Avoidance." *ACM Transactions on Knowledge Discovery from Data*, vol. 6, no. 4, 2012, article 15.

Lundberg, Scott M., and Su-In Lee. "A Unified Approach to Interpreting Model Predictions." *Advances in Neural Information Processing Systems*, vol. 30, 2017.

Lynch, Kieran. "Pirelli Confirms 2027 F1 Tyre Range with Major Changes." *GPblog*, via *Yahoo Sports*, 5 Dec. 2026, sports.yahoo.com/f1/articles/pirelli-confirms-2027-f1-tyre-082900430.html. Accessed 6 Dec. 2026.

Noble, Jon. "Two Big Tyre Changes for F1 2026 Revealed." *The Race*, 23 June 2025, www.the-race.com/formula-1/two-big-tyre-changes-for-f1-2026-revealed/. Accessed 6 Dec. 2026.

Partridge, Jarrod. "F1 Fuel Flow in 2026: 3000MJ/h and the 70kg Race Allowance." *F1 Chronicle*, 4 Mar. 2026, f1chronicle.com/f1-fuel-flow-2026-explained. Accessed 6 Dec. 2026.

Pedregosa, Fabian, et al. "Scikit-learn: Machine Learning in Python." *Journal of Machine Learning Research*, vol. 12, 2011, pp. 2825–2830.

"Pirelli Confirm 2026 Tyre Compounds as F1 Gets Set for a New Era of Regulations." *Formula1.com*, 25 Nov. 2025, www.formula1.com/en/latest/article/pirelli-confirm-2026-tyre-compounds-as-f1-gets-set-for-a-new-era-of.6la0zKVsCYwWk9AAISz4Yw. Accessed 6 Dec. 2026.

Quiñonero-Candela, Joaquin, et al., editors. *Dataset Shift in Machine Learning*. MIT Press, 2009.

Roberts, David R., et al. "Cross-Validation Strategies for Data with Temporal, Spatial, Hierarchical, or Phylogenetic Structure." *Ecography*, vol. 40, no. 8, 2017, pp. 913–929.

Saito, Takaya, and Marc Rehmsmeier. "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets." *PLOS ONE*, vol. 10, no. 3, 2015, e0118432.

Schaefer, Philipp, et al. *FastF1*. GitHub, github.com/theOehrly/Fast-F1. Accessed 6 Dec. 2026.

Singh, Veerendra. "Pirelli Targets Boring One-Stop F1 Races with Expanded 2027 Tire Options." *F1 Chronicle*, via *Yahoo Sports*, 5 Dec. 2026, sports.yahoo.com/f1/articles/pirelli-targets-boring-one-stop-100822715.html. Accessed 6 Dec. 2026.

TracingInsights. *2026 Public F1 Telemetry Files*. GitHub, github.com/TracingInsights/2026. Accessed 6 Dec. 2026.

</div>

## Acknowledgement

The race data in this project comes from the open-source FastF1 library by Philipp Schaefer and its contributors, which decodes the official Formula 1 timing feed, and from the TracingInsights public archive, which shares FastF1's output for every session. FastF1 and TracingInsights are unofficial projects and are not associated with Formula 1. The analysis would not have been possible without the open-source Python ecosystem, especially pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn, SHAP, matplotlib, seaborn and plotly. Background on the 2026 regulations and the 2027 tyres comes from the news sources listed in the references.

I used an AI assistant, Claude (Anthropic), during this project. I used it to brainstorm and refine the project idea and plan, to help write and debug the Python code for data loading, cleaning, feature engineering, the experiments, the simulator and the plots, to search for and check facts about the 2026 rules and the 2027 tyres, and to help draft and edit the text of this report. I chose the research questions, ran every experiment on the real data, checked the results and figures, and reviewed and edited the code and the writing. All the numbers in this report come from the code in the repository, and I take responsibility for the analysis and conclusions.

This was an individual project, so there is no team contributions section.
