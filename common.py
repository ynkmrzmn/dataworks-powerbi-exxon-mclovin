"""
COMMON - helpers shared by all steps: input-file lookup, safe saving, the metrics file,
template date reading, the quarterly data container, and the forecasting model's state,
step and roll-forward functions. Importing this module runs nothing.
"""
from pathlib import Path
import json
import os
import platform
import shutil
from datetime import datetime
from importlib import metadata

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

import config as C

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
MODELS = HERE / "models"
CHARTS = OUT / "charts"
BACKUP = OUT / "backup"


class PipelineError(Exception):
    """A problem the user can fix. run_all.py shows it as a plain message, not a traceback."""


# ---------------------------------------------------------------
# Files and folders
# ---------------------------------------------------------------
def ensure_folders():
    for folder in (OUT, MODELS, CHARTS):
        folder.mkdir(parents=True, exist_ok=True)


def _matches(keyword, root):
    root = Path(root)
    return sorted(
        p for p in root.rglob("*.xlsx")
        if keyword in p.name.lower().replace("_", " ")
        and not p.name.startswith("~$")                  # Excel's temporary lock files
        and "completed" not in p.name.lower()            # our own output
        and OUT not in p.parents and BACKUP not in p.parents
    )


def find_file(keyword, root=HERE):
    """Find exactly ONE input workbook whose name contains `keyword`.
    Stops with a clear message if there are none or several (e.g. a '(1)' copy)."""
    root = Path(root)
    found = _matches(keyword, root)
    if not found:
        seen = "\n".join(f"    {p.relative_to(root)}" for p in root.rglob("*.xlsx")) or "    (none)"
        raise PipelineError(f"No Excel file with '{keyword}' in its name inside {root}.\n"
                            f"  Excel files I can see:\n{seen}")
    if len(found) > 1:
        names = "\n".join(f"    {p.relative_to(root)}" for p in found)
        raise PipelineError(f"Found {len(found)} files matching '{keyword}' - keep only one:\n{names}")
    return found[0]


def find_files(keyword, root=HERE):
    """All input workbooks whose name contains `keyword` (e.g. the four 'Train Cases' files)."""
    return _matches(keyword, root)


def require(paths, hint):
    missing = [str(Path(p).relative_to(HERE)) for p in paths if not Path(p).exists()]
    if missing:
        raise PipelineError(f"Missing {', '.join(missing)}. {hint}")


def backup_file(path):
    """Copy an existing output to outputs/backup/ before it is overwritten."""
    path = Path(path)
    if path.exists():
        BACKUP.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        shutil.copy2(path, BACKUP / f"{stamp}_{path.name}")


def safe_save_workbook(wb, path):
    """Save to a temporary file first, then swap it in, so an interrupted save never leaves
    a half-written deliverable. The previous version is kept in outputs/backup/."""
    path = Path(path)
    backup_file(path)
    tmp = path.with_name(path.stem + ".saving" + path.suffix)
    try:
        wb.save(tmp)
        os.replace(tmp, path)
    except PermissionError:
        raise PipelineError(f"Cannot write {path.name} - it is probably open in Excel. "
                            f"Close it and run again.") from None
    finally:
        tmp.unlink(missing_ok=True)                    # never leave a half-saved copy behind


def save_metrics(**values):
    """Add numbers to outputs/metrics.json (used by charts, dashboard and tests).
    Written to a temporary file first and then swapped in, so an interruption can't damage it."""
    path = OUT / "metrics.json"
    data = load_metrics()
    data.update({k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in values.items()})
    tmp = path.with_name(path.name + ".saving")
    try:
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_metrics():
    path = OUT / "metrics.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        raise PipelineError("outputs/metrics.json is damaged (probably by an interrupted run). "
                            "Delete it and run:  python run_all.py") from None


PACKAGES = ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "openpyxl", "joblib", "python-calamine"]


def library_versions():
    """Python and package versions in use. Other versions give about the same forecast range,
    but a single template case can shift slightly."""
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def read_template_dates(ws):
    """Dates in column A, from row 2 down. The template's are US-style text ('04/01/2008' = 1 April 2008),
    except the last one. The forecast is written next to these rows, so a changed layout (a blank row
    inside the dates, a date that can't be read, dates out of order) stops with a clear message."""
    values = [ws.cell(row=r, column=1).value for r in range(2, ws.max_row + 1)]
    while values and values[-1] is None:                   # empty rows after the last date are fine
        values.pop()
    out = []
    for row, v in enumerate(values, start=2):
        where = f"sheet '{ws.title}', cell A{row}"
        if v is None:
            raise PipelineError(f"Blank row in the template dates ({where}). Use the original template.")
        parsed = None
        if isinstance(v, str):
            for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
                try:
                    parsed = pd.to_datetime(v.strip(), format=fmt)
                    break
                except ValueError:
                    pass
        else:
            try:
                parsed = pd.Timestamp(v)
            except (TypeError, ValueError):
                pass
        if parsed is None:
            raise PipelineError(f"Cannot read the date '{v}' ({where}); expected e.g. 04/01/2008. "
                                f"Use the original template.")
        out.append(parsed)
    dates = pd.DatetimeIndex(out)
    if len(dates) == 0:
        raise PipelineError(f"No dates found in column A of sheet '{ws.title}'. Use the original template.")
    back = np.flatnonzero(np.diff(dates.asi8) <= 0)
    if len(back):
        raise PipelineError(f"Template dates go backwards at sheet '{ws.title}', cell A{back[0] + 3} "
                            f"({dates[back[0] + 1]:%d %b %Y} after {dates[back[0]]:%d %b %Y}). Use the original template.")
    return dates


# ---------------------------------------------------------------
# Data from Step 1
# ---------------------------------------------------------------
class Data:
    """Quarterly data in the simulator's convention:
    the rate at date t is the AVERAGE rate over the quarter that ENDS at t."""

    def __init__(self):
        require([OUT / "cases_quarterly.csv", OUT / "field_quarterly.csv", OUT / "field_next_quarter.csv"],
                "Run step 1 first.")
        cases = pd.read_csv(OUT / "cases_quarterly.csv", parse_dates=["date"]).sort_values(["case", "t"])
        self.field = pd.read_csv(OUT / "field_quarterly.csv", parse_dates=["date"])
        self.next_q = pd.read_csv(OUT / "field_next_quarter.csv", parse_dates=["date"]).iloc[0]
        self.knob_table = cases.groupby("case")[C.KNOBS].first()
        self.dates = self.field["date"]
        self.days = self.dates.diff().dt.days.fillna(0).to_numpy(dtype=float)
        self.n_t = len(self.dates)
        self.oil, self.wat, self.knobs = {}, {}, {}
        for case, g in cases.groupby("case"):
            self.oil[case] = rates_from_cum(g["oil_cum"].values, self.days)
            self.wat[case] = rates_from_cum(g["water_cum"].values, self.days)
            self.knobs[case] = g[C.KNOBS].iloc[0].values.astype(float)
        self.field_oil = rates_from_cum(self.field["oil_cum"].values, self.days)
        self.field_wat = rates_from_cum(self.field["water_cum"].values, self.days)
        self.knob_low = self.knob_table.min().values
        self.knob_high = self.knob_table.max().values

    def t_of(self, date):
        return list(self.dates).index(pd.Timestamp(date))


def rates_from_cum(cum, days):
    out = np.zeros(len(cum))
    out[1:] = np.diff(cum) / np.where(days[1:] > 0, days[1:], np.nan)
    return np.nan_to_num(out)


# ---------------------------------------------------------------
# The forecasting model: state -> change over the next quarter
# ---------------------------------------------------------------
def logit(p):
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-x))


STATE_NAMES = C.KNOBS + ["log_oil", "logit_water_cut", "log_liquid", "cum_oil", "recovery_index", "cum_water"]

_OIP_PER_PORO = {}


def oil_in_place(poro_mult):
    """Oil-filled pore volume (reservoir barrels) for a porosity multiplier, measured from the
    3D grid files in Step 0: every case's grid has oil-filled pore volume = constant x porosity
    multiplier, so this works for any knob setting, not only the 100 simulated cases."""
    if "value" not in _OIP_PER_PORO:
        value = load_metrics().get("oil_pore_volume_per_poro")
        if value is None:
            raise PipelineError("Oil in place is unknown. Run step 0 (read the 3D grid files) first.")
        _OIP_PER_PORO["value"] = float(value)
    return _OIP_PER_PORO["value"] * np.asarray(poro_mult, dtype=float)


def make_state(knobs, oil, water, cum_oil, cum_water):
    """'Where production is now'. One row per case/scenario."""
    oil, water, cum_oil, cum_water = map(np.atleast_1d, (oil, water, cum_oil, cum_water))
    knobs = np.atleast_2d(knobs)
    if len(knobs) == 1 and len(oil) > 1:
        knobs = np.repeat(knobs, len(oil), axis=0)
    liquid = oil + water
    wcut = np.clip(water / liquid, C.EPS, 1 - C.EPS)
    recovery_index = cum_oil / oil_in_place(knobs[:, 1])      # oil produced / oil in place (from the grid)
    return np.column_stack([knobs, np.log(oil), logit(wcut), np.log(liquid),
                            cum_oil / 1e7, recovery_index, cum_water / 1e7])


def make_targets(method, oil, water, oil_next, water_next, days_next):
    wc = np.clip(water / (oil + water), C.EPS, 1 - C.EPS)
    wc_next = np.clip(water_next / (oil_next + water_next), C.EPS, 1 - C.EPS)
    if method == "oil":
        return [np.log(oil_next / oil), logit(wc_next) - logit(wc)]
    # "liquid": change in liquid rate + water-cut rise per million barrels of oil produced
    return [np.log((oil_next + water_next) / (oil + water)),
            (logit(wc_next) - logit(wc)) / (oil * days_next / 1e6)]


def take_step(method, pred, oil, water, days_next, liquid_cap=None):
    """Apply one predicted change. Physical limits: water cut never falls,
    liquid never exceeds liquid_cap (today's level when operations are assumed unchanged)."""
    wc = np.clip(water / (oil + water), C.EPS, 1 - C.EPS)
    if method == "oil":
        oil_next = oil * np.exp(pred[:, 0])
        wc_next = expit(logit(wc) + pred[:, 1])
        return oil_next, oil_next * wc_next / (1 - wc_next)
    liquid_next = (oil + water) * np.exp(pred[:, 0])
    if liquid_cap is not None:
        liquid_next = np.minimum(liquid_next, liquid_cap)
    slope = np.maximum(pred[:, 1], 0.0)
    wc_next = expit(logit(wc) + slope * (oil * days_next / 1e6))
    return liquid_next * (1 - wc_next), liquid_next * wc_next


def build_training_set(data, method, case_list, t_end, first_t=5):
    """Every (quarter -> next quarter) pair before t_end. first_t=5 (Apr 1999) is the first
    quarter whose previous quarter also produced."""
    X, Y = [], []
    for case in case_list:
        o, w = data.oil[case], data.wat[case]
        cum_o, cum_w = np.cumsum(o * data.days), np.cumsum(w * data.days)
        ts = np.arange(first_t, t_end)
        X.append(make_state(data.knobs[case], o[ts], w[ts], cum_o[ts], cum_w[ts]))
        Y += [make_targets(method, o[t], w[t], o[t + 1], w[t + 1], data.days[t + 1]) for t in ts]
    return np.vstack(X), np.array(Y)


def new_model(seed=0):
    return RandomForestRegressor(**C.FOREST, random_state=seed, n_jobs=-1)


def roll_forward(model, method, knobs, oil, water, cum_oil, cum_water, days_list, delta=None, liquid_cap=None):
    """Apply the model quarter after quarter for many rows at once.
    delta: optional persistent error per row (n_rows x 2) used for uncertainty scenarios."""
    oil, water = np.atleast_1d(oil).astype(float), np.atleast_1d(water).astype(float)
    cum_oil, cum_water = np.atleast_1d(cum_oil).astype(float), np.atleast_1d(cum_water).astype(float)
    n = max(len(oil), 1 if delta is None else len(delta))
    oil, water, cum_oil, cum_water = (np.resize(a, n) for a in (oil, water, cum_oil, cum_water))
    knobs = np.atleast_2d(knobs)
    knobs = np.repeat(knobs, n, axis=0) if len(knobs) == 1 else knobs
    oils, waters = [], []
    for d in days_list:
        pred = model.predict(make_state(knobs, oil, water, cum_oil, cum_water))
        if delta is not None:
            pred = pred + delta
        oil, water = take_step(method, pred, oil, water, d, liquid_cap)
        cum_oil, cum_water = cum_oil + oil * d, cum_water + water * d
        oils.append(oil)
        waters.append(water)
    return np.array(oils).T, np.array(waters).T      # (rows, quarters)


def one_step_residuals(model, method, knobs, o, w, days, t_from, t_to):
    """Actual minus predicted change, for transitions t -> t+1 with t in [t_from, t_to)."""
    cum_o, cum_w = np.cumsum(o * days), np.cumsum(w * days)
    ts = np.arange(t_from, t_to)
    S = make_state(knobs, o[ts], w[ts], cum_o[ts], cum_w[ts])
    actual = np.array([make_targets(method, o[t], w[t], o[t + 1], w[t + 1], days[t + 1]) for t in ts])
    return actual - model.predict(S)


def pick_scenarios(final_oil, final_water, percentiles):
    """Pick one future per percentile of total oil (Case 1 = lowest ... Case 10 = highest).
    Many futures tie on total oil, so among those close to each percentile (within a quarter
    of the gap to the next percentile) take the one with the most typical total water.
    Totals are rounded to thousands of barrels first, so every computer picks the same futures."""
    oil = np.round(np.asarray(final_oil, dtype=float) / 1e3)
    wat = np.round(np.asarray(final_water, dtype=float) / 1e3)
    targets = np.percentile(oil, percentiles)
    gaps = np.diff(targets)
    picked = []
    for k, target in enumerate(targets):
        neighbours = [g for g in (gaps[k - 1] if k > 0 else None, gaps[k] if k < len(gaps) else None) if g is not None]
        window = 0.25 * min(neighbours)
        near = [int(i) for i in np.flatnonzero(np.abs(oil - target) <= window) if int(i) not in picked]
        if not near:
            near = [int(next(i for i in np.argsort(np.abs(oil - target), kind="stable") if int(i) not in picked))]
        typical = np.median(wat[near])
        picked.append(min(near, key=lambda i: (abs(wat[i] - typical), abs(oil[i] - target), i)))
    return picked
