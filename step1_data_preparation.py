"""
STEP 1 - DATA PREPARATION
=========================
Reads 01 Introduction and 02 Field Production, joins the grid measurements from step 0 and
builds clean quarterly tables:
  outputs/cases_quarterly.csv     100 simulation cases x quarterly dates (1998-2008)
  outputs/field_quarterly.csv     the real field on the same dates
  outputs/field_next_quarter.csv  the field's Jan-Mar 2008 quarter (last row of Field Production)

Date convention: the simulator reports each rate at the END of its quarter, while the Field
Production sheet lists it at the START. The field is shifted onto the simulator convention,
and the step verifies that rates and running totals then agree exactly.
"""
import numpy as np
import pandas as pd

import config as C
from common import OUT, PipelineError, ensure_folders, find_file, require, save_metrics

CURVE_SHEETS = {
    "oil_rate": "Oil production rate", "water_rate": "Water production rate",
    "gas_rate": "Gas production rate", "oil_cum": "Oil production cumulative",
    "water_cum": "Water production cumulative", "gas_cum": "Gas production cumulative",
}
FIELD_COLS = {
    "oil_rate": "Oil production rate (STB/d)", "water_rate": "Water production rate (STB/d)",
    "gas_rate": "Gas production rate (MSCF/d)", "water_inj_rate": "Water injection rate (STB/d)",
}


def main():
    ensure_folders()
    intro_file = find_file(C.FILE_KEYWORDS["intro"])
    field_file = find_file(C.FILE_KEYWORDS["field"])
    print(f"Reading {intro_file.name} and {field_file.name} (about a minute)...")

    # 1. The 4 knobs per case
    knobs = pd.read_excel(intro_file, sheet_name="Uncertainty Values").rename(columns={
        "Item": "case", "Fault Transmissibility": "fault_trans", "Porosity Multiplier": "poro_mult",
        "Permeability Multiplier": "perm_mult", "Aquifer Pore Volume": "aquifer_pv"})
    missing = [k for k in C.KNOBS if k not in knobs.columns]
    if missing:
        raise PipelineError(f"'Uncertainty Values' sheet is missing columns {missing}. Found: {list(knobs.columns)}")
    knobs["case"] = knobs["case"].astype(str).str.replace("Case", "").str.strip().astype(int)
    knobs = knobs[["case"] + C.KNOBS]                       # ignore any extra columns
    if sorted(knobs["case"]) != list(C.ALL_CASES):
        raise PipelineError(f"Expected cases 1-100 in 'Uncertainty Values', found {len(knobs)} rows.")

    # 2. Real field (quarterly)
    fs = pd.read_excel(field_file, sheet_name="Field Production")
    fs["Date"] = pd.to_datetime(fs["Date"])
    dates = fs["Date"]
    days = dates.diff().dt.days

    # 3. Simulated curves: keep only the quarterly dates
    def read_curves(sheet):
        df = pd.read_excel(field_file, sheet_name=sheet, header=1).iloc[1:]   # drop units row
        df["Date"] = pd.to_datetime(df["Date"])
        df = df[df["Date"].isin(dates)].groupby("Date").first().reindex(dates)
        return df.apply(pd.to_numeric)

    curves = {name: read_curves(sheet) for name, sheet in CURVE_SHEETS.items()}
    case_cols = [f"Case_{c}" for c in C.ALL_CASES]
    for name, df in curves.items():
        absent = [c for c in case_cols + ["RAMP_History"] if c not in df.columns]
        if absent:
            raise PipelineError(f"Sheet '{CURVE_SHEETS[name]}' is missing columns {absent[:5]}...")
        if df[case_cols].isna().any().any():
            raise PipelineError(f"Sheet '{CURVE_SHEETS[name]}' has cases without a value on a quarterly date.")

    # 4. Long table: one row per case per quarter
    rows = []
    for case in C.ALL_CASES:
        part = pd.DataFrame({"case": case, "date": dates.values, "t": range(len(dates))})
        for name in CURVE_SHEETS:
            part[name] = curves[name][f"Case_{case}"].values
        rows.append(part)
    cases = pd.concat(rows, ignore_index=True).merge(knobs, on="case")
    # Join what Step 0 measured in the 3D grid files (oil in place etc.) to every case
    require([OUT / "grid_features.csv"], "Run step 0 first (it reads the 03-08 grid files).")
    grid = pd.read_csv(OUT / "grid_features.csv")[["case", "pore_volume", "oil_pore_volume", "water_pore_volume"]]
    cases = cases.merge(grid, on="case", how="left")
    for col in ("oil_cum", "water_cum", "gas_cum"):
        if (cases.groupby("case")[col].diff().dropna() < -1e-6).any():
            raise PipelineError(f"Simulated {col} decreases somewhere - running totals must never fall.")
    cases.to_csv(OUT / "cases_quarterly.csv", index=False)

    # 5. Real field on the simulator convention (rate listed one quarter earlier)
    field = pd.DataFrame({"date": dates.values, "t": range(len(dates))})
    for name, col in FIELD_COLS.items():
        field[name] = fs[col].shift(1).fillna(0).values
    for name in ("oil_cum", "water_cum", "gas_cum"):
        field[name] = curves[name]["RAMP_History"].values
    check = (field["oil_cum"].shift(1) + field["oil_rate"] * days - field["oil_cum"]).abs() / field["oil_cum"].clip(lower=1)
    if check.dropna().max() > 1e-4:
        raise PipelineError("Field rates and running totals do not line up after the one-quarter shift - "
                            "the data layout may have changed.")
    field.to_csv(OUT / "field_quarterly.csv", index=False)

    # The last Field Production row is the rate for the quarter AFTER the last running total.
    nxt = fs.iloc[-1]
    next_q = pd.DataFrame([{"date": dates.iloc[-1] + pd.DateOffset(months=3),
                            **{name: nxt[col] for name, col in FIELD_COLS.items()}}])
    next_q.to_csv(OUT / "field_next_quarter.csv", index=False)

    # 6. Checks and key numbers
    gor = (cases["gas_cum"] / cases["oil_cum"]).replace([np.inf, -np.inf], np.nan).dropna()
    prod = slice(4, None)
    fo, fw = field["oil_rate"].values[prod], field["water_rate"].values[prod]
    scores = {}
    for case, g in cases.groupby("case"):
        so, sw = g["oil_rate"].values[prod], g["water_rate"].values[prod]
        scores[case] = (np.sqrt(np.mean((so - fo) ** 2)) / fo.max() + np.sqrt(np.mean((sw - fw) ** 2)) / fw.max()) / 2
    best = pd.Series(scores).sort_values()

    print("\n================ STEP 1 CHECKS ================")
    print(f"Cases: {cases['case'].nunique()} | quarterly dates: {len(dates)} ({dates.iloc[0]:%b %Y} - {dates.iloc[-1]:%b %Y})")
    print(f"Real field: rates and running totals agree after the shift (max error {check.dropna().max():.4%})")
    print(f"Gas / oil ratio in all cases: {gor.min():.4f} - {gor.max():.4f}")
    print(f"Grid measurements (Step 0) joined for {cases.dropna(subset=['oil_pore_volume'])['case'].nunique()} cases")
    print("Closest given cases to the real field: " + ", ".join(f"Case {c} ({s:.1%})" for c, s in best.head(3).items()))
    print(f"Next real quarter available: {next_q['date'][0]:%b %Y} (oil {next_q['oil_rate'][0]:,.0f} b/d)")
    print("Saved outputs/cases_quarterly.csv, field_quarterly.csv, field_next_quarter.csv")
    save_metrics(best_given_case=int(best.index[0]), best_given_case_mismatch=best.iloc[0],
                 field_oil_cum_hist=field["oil_cum"].iloc[-1], field_water_cum_hist=field["water_cum"].iloc[-1],
                 field_gas_cum_hist=field["gas_cum"].iloc[-1], history_end=str(dates.iloc[-1].date()))


if __name__ == "__main__":
    main()
