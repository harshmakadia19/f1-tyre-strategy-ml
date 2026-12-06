"""Central configuration: every tunable number of the project lives here.

Changing a value here (for example the fuel penalty) changes it everywhere,
which keeps the notebooks, scripts and report consistent.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                 # one parquet per race
PROCESSED_DIR = DATA_DIR / "processed"     # cleaned / feature tables
FASTF1_CACHE = DATA_DIR / "fastf1_cache"
FIG_DIR = ROOT / "reports" / "figures"
INTERACTIVE_DIR = FIG_DIR / "interactive"  # plotly HTML files
RESULTS_DIR = ROOT / "reports" / "results"  # CSV tables of every experiment

for _d in (RAW_DIR, PROCESSED_DIR, FIG_DIR, INTERACTIVE_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
SEASONS = [2022, 2023, 2024, 2025, 2026]
OLD_ERA = [2022, 2023, 2024, 2025]        # ground-effect era, wide tyres
NEW_ERA = [2026]                          # 2026 regulations, narrower tyres

# "tracinginsights" downloads FastF1-generated JSON files from GitHub (no F1
# account needed, fast). "fastf1" calls the FastF1 API directly. Both produce
# the same columns (see data_loader.STANDARD_COLUMNS).
DATA_BACKEND = "tracinginsights"
TRACINGINSIGHTS_URL = "https://raw.githubusercontent.com/TracingInsights/{season}/main/{event}/Race/{file}"

DRY_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
COMPOUND_HARDNESS = {"SOFT": 0, "MEDIUM": 1, "HARD": 2}
WET_RACE_THRESHOLD = 0.05   # race dropped if >5% of its laps are on INTER/WET tyres

# ----------------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------------
# Fuel correction. Rule of thumb: every kg of fuel costs ~0.03 s per lap.
# Race fuel was capped at 110 kg in 2022-2025 and about 70 kg in 2026, so the
# penalty per lap of fuel remaining is 0.03 * fuel_kg / race_laps (s/lap).
FUEL_PENALTY_S_PER_KG = 0.03
RACE_FUEL_KG = {2022: 110, 2023: 110, 2024: 110, 2025: 110, 2026: 70}
FUEL_SENSITIVITY = [0.02, 0.03, 0.04]      # s/kg values for the sensitivity check
FIELD_SLOPE_MIN_LAPS = 30                # laps needed before the race-so-far slope is trusted
OUTLIER_FACTOR = 1.07                    # 107% of the driver's stint median
BASELINE_LAPS = 3                        # first N clean laps define stint baseline
MIN_STINT_CLEAN_LAPS = 6                 # stints shorter than this are dropped
PIT_HORIZON = 2                          # predict a pit entry this lap or next
TRAFFIC_GAP_S = 1.0                      # "in traffic" = less than 1 s behind a car

# ----------------------------------------------------------------------------
# Modelling
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3
N_SEARCH_ITER = 12
ADAPTATION_N = [0, 2, 4, 8, 12]          # E3: number of 2026 races added
ADAPTATION_TEST_FROM_ROUND_INDEX = 12    # E3: test on 2026 races after the 12th

# ----------------------------------------------------------------------------
# Strategy simulator
# ----------------------------------------------------------------------------
DEG_MULTIPLIERS = [1.0, 1.1, 1.2, 1.3]   # 1.0 = 2026; >1 = 2027 what-if
MIN_STINT_LAPS = 8
MAX_STOPS = 3
STINT_LENGTH_QUANTILE = 0.95             # longest allowed stint per compound

# Colours (compound colours follow the F1 broadcast convention; HARD is grey
# instead of white so it is visible on a white page).
COMPOUND_COLORS = {"SOFT": "#ec4647", "MEDIUM": "#f2a600", "HARD": "#666666"}
ERA_COLORS = {"2022-2025": "#257de0", "2026": "#f47230"}
MODEL_COLORS = {"Ridge": "#257de0", "Random Forest": "#00b894", "XGBoost": "#f47230",
                "Mean baseline": "#9c9c9c", "Logistic Regression": "#257de0"}
