"""
CONFIG - all pipeline settings in one place.
"""

# Input workbooks, located anywhere inside the project folder by these keywords
FILE_KEYWORDS = {
    "intro": "introduction",          # 01 Introduction.xlsx
    "field": "field production",      # 02 Field Production.xlsx
    "template": "template",           # 09 Template Deliverable.xlsx
}

# 3D grid workbooks (03-08), one sheet per simulation case ("Case N")
GRID_KEYWORDS = ["train cases", "validation", "test cases"]
REQUIRE_ALL_GRID_CASES = True        # stop if any of the 100 cases is missing from the grid workbooks

# The four uncertain reservoir parameters ("knobs") varied across the 100 simulation cases
KNOBS = ["fault_trans", "poro_mult", "perm_mult", "aquifer_pv"]
KNOB_LABELS = {
    "fault_trans": "Fault transmissibility",
    "poro_mult": "Porosity multiplier",
    "perm_mult": "Permeability multiplier",
    "aquifer_pv": "Aquifer pore volume",
}

# Case split, as provided by the organisers
TRAIN = range(1, 71)        # 03-06 Train Cases
VALID = range(71, 86)       # 07 Validation Cases
TEST = range(86, 101)       # 08 Test Cases
ALL_CASES = range(1, 101)

# Forecast model (step 2)
FORECAST_METHOD = "liquid"   # total liquid + water-cut rise per barrel of oil; stable over 20 years (step 2)
FOREST = dict(n_estimators=100, min_samples_leaf=5, max_features=0.6)
N_MODELS = 10                # bootstrap ensemble size
BACKTEST_ORIGINS = ["2004-01-01", "2005-01-01", "2006-01-01"]
EPS = 1e-3                   # keeps the water cut strictly between 0 and 1

# Uncertainty calibration (step 2)
TARGET_COVERAGE = 0.80                           # the P10-P90 range should contain the truth 80% of the time
ERROR_SCALES = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5]  # candidate widening factors, chosen on validation cases

# History matching (step 3)
N_SAMPLES = 50_000           # parameter combinations evaluated with the proxy
N_REFINE = 20                # best combinations refined with an optimiser
GOOD_FRACTION = 0.01         # share of combinations kept as good matches

# Forecast scenarios written to the template (step 4)
N_SCENARIOS = 10                                                  # template sheets "Case 1" ... "Case 10"
SCENARIO_PERCENTILES = [5, 15, 25, 35, 45, 55, 65, 75, 85, 95]   # Case 1 = lowest ... Case 10 = highest

# Forecast starting point (step 4)
#   "observed": start from the last quarter in the organisers' field data (Jan-Mar 2008,
#               dated 1 Apr 2008), so every quarter provided is used.
#   "predict":  strict alternative that ignores that quarter and predicts it from January 2008.
# In both modes, step 4 also predicts Jan-Mar 2008 without seeing it, as an accuracy check.
FORECAST_START_MODE = "observed"

# Uncertainty ensemble (step 4)
#   "paired":     each of the 10 matched parameter sets with its own model x 90 error samples
#                 = 900 forecast paths; the setting the uncertainty range was calibrated with.
#   "all_models": every parameter set with all 10 models = 9,000 paths; wider and not calibrated.
ENSEMBLE_MODE = "paired"

# Illustrative economics (business view only)
OIL_PRICE_USD = 70.0         # USD per barrel of oil
LIQUID_COST_USD = 5.0        # USD to lift and handle one barrel of liquid (oil + water)

SEED = 42                    # random seed, for reproducible results
