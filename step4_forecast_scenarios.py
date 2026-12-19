"""
STEP 4 - FORECAST SCENARIOS AND TEMPLATE
========================================
Forecasts the field quarterly from April 2008 to January 2028 and fills the competition
template.
  - Starting point (config FORECAST_START_MODE): "observed" starts from the last quarter in
    the organisers' field data (Jan-Mar 2008); "predict" predicts that quarter as well.
  - 900 futures: each of the 10 history-matched parameter sets with its model, combined with
    the 90 calibrated error samples from step 2 (config ENSEMBLE_MODE = "paired").
  - Physical limits: water cut never falls; total liquid never exceeds its current level.
  - The futures at the 5th, 15th ... 95th percentile of total oil are written to the template
    sheets Case 1 (lowest) ... Case 10 (highest) as cumulative gas, oil and water.
  - Accuracy check: the Jan-Mar 2008 quarter is predicted from January 2008 without seeing it
    and compared with the actual value.
  - Business view: water-cut milestones and an illustrative economic limit per scenario.

Outputs: outputs/09_Template_Deliverable_COMPLETED.xlsx, forecast_scenarios.csv,
         forecast_bands.csv, scenario_summary.csv
"""

import numpy as np
import pandas as pd
import joblib

from openpyxl import load_workbook

import config as C

from common import (
    MODELS,
    OUT,
    Data,
    PipelineError,
    ensure_folders,
    find_file,
    make_state,
    oil_in_place,
    one_step_residuals,
    pick_scenarios,
    read_template_dates,
    require,
    roll_forward,
    safe_save_workbook,
    save_metrics,
)


def main():

    ensure_folders()
    data = Data()

    require(
        [
            MODELS / "forecaster.joblib",
            MODELS / "error_samples.csv",
            OUT / "matched_knobs.csv",
        ],
        "Run Steps 2 and 3 first."
    )

    bundle = joblib.load(MODELS / "forecaster.joblib")

    method = bundle["method"]
    models = bundle["models"]
    scale = bundle["error_scale"]

    samples = pd.read_csv(MODELS / "error_samples.csv")

    matched = pd.read_csv(OUT / "matched_knobs.csv")

    start_mode = C.FORECAST_START_MODE
    ensemble_mode = C.ENSEMBLE_MODE

    if start_mode not in ("predict", "observed"):
        raise PipelineError("FORECAST_START_MODE must be 'predict' or 'observed'.")

    if ensemble_mode not in ("paired", "all_models"):
        raise PipelineError("ENSEMBLE_MODE must be 'paired' or 'all_models'.")

    if len(models) == 0:
        raise PipelineError("No trained forecasting models found.")

    if len(matched) != C.N_SCENARIOS:
        raise PipelineError("The number of history matches does not equal N_SCENARIOS.")

    # Template and forecast dates
    template_file = find_file(C.FILE_KEYWORDS["template"])

    wb = load_workbook(template_file)

    sheets = [f"Case {k}" for k in range(1, C.N_SCENARIOS + 1)]

    missing = [name for name in sheets if name not in wb.sheetnames]

    if missing:
        raise PipelineError(f"Template missing sheets: {missing}")

    dates = read_template_dates(wb[sheets[0]])

    last_hist = pd.Timestamp(data.dates.iloc[-1])

    nq = data.next_q

    if dates[0] != pd.Timestamp(nq["date"]):
        raise PipelineError("The template's first date does not match the expected next quarter.")

    timeline = pd.DatetimeIndex([last_hist]).append(dates)

    days = timeline.to_series().diff().dt.days.to_numpy(dtype=float)[1:]

    if (days <= 0).any():
        raise PipelineError("Invalid forecast dates or day intervals.")

    print(f"Template: {len(sheets)} sheets x {len(dates)} quarters")
    print(f"Forecast period: {dates[0]:%b %Y} - {dates[-1]:%b %Y}")
    print("Starting condition:", start_mode)
    print("Ensemble mode:", ensemble_mode)

    # Starting point: the last quarter in the field data ("observed") or January 2008 ("predict")
    hist_oil = float(data.field["oil_cum"].iloc[-1])
    hist_water = float(data.field["water_cum"].iloc[-1])
    hist_gas = float(data.field["gas_cum"].iloc[-1])

    if start_mode == "predict":
        base_oil = float(data.field_oil[-1])
        base_water = float(data.field_wat[-1])
        base_gas = float(data.field["gas_rate"].iloc[-1])
        base_cum_oil = hist_oil
        base_cum_water = hist_water
        future_days = days
    else:
        base_oil = float(nq["oil_rate"])
        base_water = float(nq["water_rate"])
        base_gas = float(nq["gas_rate"])
        base_cum_oil = hist_oil + base_oil * days[0]
        base_cum_water = hist_water + base_water * days[0]
        future_days = days[1:]

    if base_oil <= 0 or base_water < 0:
        raise PipelineError("Invalid starting production rates.")

    gor = base_gas / base_oil

    liquid_cap = base_oil + base_water

    print(f"Starting oil rate: {base_oil:,.1f} STB/d")
    print(f"Starting water rate: {base_water:,.1f} STB/d")

    # Calibrated error samples, centred so that they add spread but no bias
    E = samples[["d_liquid", "d_slope"]].to_numpy(dtype=float)

    if len(E) == 0:
        raise PipelineError("No uncertainty samples found.")

    E = scale * (E - E.mean(axis=0))

    # Futures: each matched parameter set with its model, for every error sample
    oil_paths = []
    water_paths = []
    origin = []

    for k in range(C.N_SCENARIOS):
        knobs = matched.loc[k, C.KNOBS].to_numpy(dtype=float)
        if ensemble_mode == "all_models":
            model_indices = range(len(models))
        else:
            model_indices = [k % len(models)]
        for model_idx in model_indices:
            model = models[model_idx]
            po, pw = roll_forward(model, method, knobs, base_oil, base_water, base_cum_oil, base_cum_water,
                                  future_days, delta=E, liquid_cap=liquid_cap)
            if start_mode == "observed":
                po = np.column_stack([np.full(len(E), base_oil), po])
                pw = np.column_stack([np.full(len(E), base_water), pw])
            oil_paths.append(po)
            water_paths.append(pw)
            origin.extend([(k + 1, model_idx + 1, error_idx + 1) for error_idx in range(len(E))])

    oil = np.vstack(oil_paths)
    wat = np.vstack(water_paths)

    if oil.shape[1] != len(dates):
        raise PipelineError("Forecast length does not match template.")
    if not np.isfinite(oil).all():
        raise PipelineError("Non-finite oil predictions detected.")
    if not np.isfinite(wat).all():
        raise PipelineError("Non-finite water predictions detected.")
    if (oil < 0).any() or (wat < 0).any():
        raise PipelineError("Negative production rates detected.")

    print(f"Generated {len(oil):,} possible future trajectories.")

    # Running totals; gas follows oil at the field's current gas-oil ratio
    cum_oil = hist_oil + np.cumsum(oil * days, axis=1)
    cum_wat = hist_water + np.cumsum(wat * days, axis=1)
    cum_gas = hist_gas + gor * (cum_oil - hist_oil)
    gas = oil * gor
    wc = wat / (oil + wat)

    # Ten scenarios at the 5th ... 95th percentile of total oil (Case 1 = lowest)
    final = cum_oil[:, -1]

    picked = pick_scenarios(final, cum_wat[:, -1], C.SCENARIO_PERCENTILES)

    picked = sorted(picked, key=lambda i: final[i])

    # Fill the template (column A is left exactly as provided)
    for s, idx in enumerate(picked):
        ws = wb[sheets[s]]
        if not read_template_dates(ws).equals(dates):
            raise PipelineError(f"Dates on {sheets[s]} do not match.")
        for r in range(len(dates)):
            ws.cell(row=r + 2, column=2, value=round(float(cum_gas[idx, r]), 2))
            ws.cell(row=r + 2, column=3, value=round(float(cum_oil[idx, r]), 2))
            ws.cell(row=r + 2, column=4, value=round(float(cum_wat[idx, r]), 2))

    out_file = OUT / "09_Template_Deliverable_COMPLETED.xlsx"

    safe_save_workbook(wb, out_file)

    # Tables for the charts and Power BI
    scenario_rows = []
    for s, idx in enumerate(picked):
        match_id, model_id, error_id = origin[idx]
        scenario_rows.append(pd.DataFrame({
            "scenario": s + 1, "percentile": C.SCENARIO_PERCENTILES[s], "date": dates,
            "oil_rate": oil[idx], "water_rate": wat[idx], "gas_rate": gas[idx], "water_cut": wc[idx],
            "oil_cum": cum_oil[idx], "water_cum": cum_wat[idx], "gas_cum": cum_gas[idx],
        }))
    pd.concat(scenario_rows, ignore_index=True).to_csv(OUT / "forecast_scenarios.csv", index=False,
                                                        date_format="%Y-%m-%d")

    bands = {"date": dates}
    arrays = [("oil_rate", oil), ("water_rate", wat), ("oil_cum", cum_oil), ("water_cum", cum_wat),
              ("gas_cum", cum_gas), ("water_cut", wc)]
    for name, arr in arrays:
        for label, q in [("low", 10), ("mid", 50), ("high", 90)]:
            bands[f"{name}_{label}"] = np.percentile(arr, q, axis=0)

    # Reference: the field's own recent trend, continued
    kn0 = matched.loc[0, C.KNOBS].to_numpy(dtype=float)

    recent = one_step_residuals(models[0], method, kn0, data.field_oil, data.field_wat, data.days,
                                data.n_t - 7, data.n_t - 1).mean(axis=0)

    trend_oil_rates, _ = roll_forward(models[0], method, kn0, base_oil, base_water, base_cum_oil,
                                      base_cum_water, future_days, delta=recent[None, :], liquid_cap=liquid_cap)

    if start_mode == "observed":
        trend_cumulative = np.r_[base_cum_oil, base_cum_oil + np.cumsum(trend_oil_rates[0] * days[1:])]
    else:
        trend_cumulative = hist_oil + np.cumsum(trend_oil_rates[0] * days)

    anchored = float(trend_cumulative[-1])
    anchored_pct = float((final < anchored).mean())
    bands["oil_cum_field_trend"] = trend_cumulative

    pd.DataFrame(bands).to_csv(OUT / "forecast_bands.csv", index=False, date_format="%Y-%m-%d")

    # Business view: water-cut milestones and an illustrative economic limit
    wc_limit = 1 - C.LIQUID_COST_USD / C.OIL_PRICE_USD

    summary_rows = []
    for s, idx in enumerate(picked):
        match_id, model_id, error_id = origin[idx]

        def first_date(mask):
            hit = np.where(mask)[0]
            if len(hit):
                return dates[hit[0]].strftime("%Y-%m")
            return "after 2028"

        econ = np.where(wc[idx] >= wc_limit)[0]
        n_econ = econ[0] if len(econ) else len(dates)
        margin = ((oil[idx, :n_econ] * C.OIL_PRICE_USD
                   - (oil[idx, :n_econ] + wat[idx, :n_econ]) * C.LIQUID_COST_USD) * days[:n_econ]).sum()

        summary_rows.append({
            "scenario": s + 1,
            "percentile": C.SCENARIO_PERCENTILES[s],
            "history_match": match_id,
            "model_id": model_id,
            "match_mismatch_pct": round(float(matched.loc[match_id - 1, "mismatch_pct"]), 2),
            "error_sample": error_id,
            "oil_in_place_mmrb": round(float(oil_in_place(matched.loc[match_id - 1, "poro_mult"])) / 1e6, 1),
            "extra_oil_mmstb": round((cum_oil[idx, -1] - hist_oil) / 1e6, 2),
            "oil_cum_2028_mmstb": round(cum_oil[idx, -1] / 1e6, 2),
            "water_cum_2028_mmstb": round(cum_wat[idx, -1] / 1e6, 2),
            "gas_cum_2028_bscf": round(cum_gas[idx, -1] / 1e6, 2),
            "oil_rate_2028": round(oil[idx, -1]),
            "water_cut_2028": round(wc[idx, -1], 3),
            "peak_water_rate": round(wat[idx].max()),
            "water_cut_90pct": first_date(wc[idx] >= 0.90),
            "economic_limit": first_date(wc[idx] >= wc_limit),
            "margin_usd_m": round(margin / 1e6, 1),
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "scenario_summary.csv", index=False)

    # How far the middle scenario goes beyond the states seen in training
    mid_idx = picked[len(picked) // 2]
    mid_match_id, _, _ = origin[mid_idx]
    kn_mid = matched.loc[mid_match_id - 1, C.KNOBS].to_numpy(dtype=float)
    st = make_state(kn_mid, oil[mid_idx], wat[mid_idx], cum_oil[mid_idx], cum_wat[mid_idx])[:, 4:]
    outside = ((st < bundle["train_min"][4:]) | (st > bundle["train_max"][4:])).any(axis=1)
    first_out = dates[np.argmax(outside)] if outside.any() else None

    # Accuracy check (both modes): predict Jan-Mar 2008 (dated Apr 2008) from January 2008
    # without seeing it and compare with the actual value, which is used only for this comparison.

    jan_oil = float(data.field_oil[-1])
    jan_water = float(data.field_wat[-1])

    first_oil, first_water = [], []

    for k in range(C.N_SCENARIOS):

        knobs_k = matched.loc[
            k, C.KNOBS
        ].to_numpy(dtype=float)

        po1, pw1 = roll_forward(
            models[k % len(models)],
            method,
            knobs_k,
            jan_oil,
            jan_water,
            hist_oil,
            hist_water,
            days[:1],
            delta=E,
            liquid_cap=jan_oil + jan_water,
        )

        first_oil.append(po1[:, 0])
        first_water.append(pw1[:, 0])

    first_oil = np.concatenate(first_oil)
    first_water = np.concatenate(first_water)

    holdout_metrics = {}

    print("\n===== APRIL 2008 HOLDOUT CHECK =====")

    for name, arr, actual in [
        ("oil", first_oil, float(nq["oil_rate"])),
        ("water", first_water, float(nq["water_rate"])),
    ]:

        predicted = float(np.median(arr))

        low, high = np.percentile(arr, [10, 90])

        error_pct = (
            100 * abs(predicted - actual)
            / max(abs(actual), 1e-12)
        )

        covered = bool(low <= actual <= high)

        print(
            f"{name.upper()}: "
            f"predicted {predicted:,.1f}, "
            f"actual {actual:,.1f}, "
            f"error {error_pct:.2f}%, "
            f"inside P10-P90: {covered}"
        )

        holdout_metrics[name] = {
            "predicted": predicted,
            "actual": actual,
            "error_pct": float(error_pct),
            "covered": covered,
        }

    # Output checks
    if ((np.diff(cum_oil[picked], axis=1) < 0).any() or (np.diff(cum_wat[picked], axis=1) < 0).any()
            or (np.diff(cum_gas[picked], axis=1) < 0).any()):
        raise PipelineError("Cumulative production decreases.")

    if (np.diff(final[picked]) < 0).any():
        raise PipelineError("The 10 scenarios are not ordered.")

    check_wb = load_workbook(out_file, read_only=True, data_only=True)
    blanks = sum(check_wb[sheet].cell(row=r, column=c).value is None
                 for sheet in sheets for r in range(2, len(dates) + 2) for c in (2, 3, 4))
    check_wb.close()
    if blanks:
        raise PipelineError(f"Completed template has {blanks} blanks.")

    # Report
    lo, md, hi = np.percentile(final - hist_oil, [10, 50, 90]) / 1e6

    print("\n===== STEP 4 RESULTS =====")
    print(f"Forecast paths: {len(oil):,}")
    print("Template: 10 cases, 80 quarters, 0 missing prediction cells")
    print(f"Additional oil: P10={lo:.2f}M, P50={md:.2f}M, P90={hi:.2f}M STB")
    print("\nSelected scenarios:")
    print(summary[["scenario", "percentile", "history_match", "model_id", "extra_oil_mmstb",
                   "oil_rate_2028", "water_cut_2028"]].to_string(index=False))
    print(f"\nRecent-trend scenario: {(anchored - hist_oil) / 1e6:.2f}M additional STB")
    if first_out is not None:
        print(f"Feature-range extrapolation from {first_out:%b %Y}; {outside.mean():.1%} of forecast quarters")
    print("Note: long-term water forecasts depend on unchanged operating conditions.")
    print("Note: historical uncertainty calibration does not establish 20-year coverage.")
    print(f"\nCompleted workbook: {out_file}")

    save_metrics(
        forecast_start_mode=start_mode,
        ensemble_mode=ensemble_mode,
        forecast_path_count=int(len(oil)),
        extra_oil_low=float(lo),
        extra_oil_mid=float(md),
        extra_oil_high=float(hi),
        anchored_extra_oil=float((anchored - hist_oil) / 1e6),
        anchored_percentile=float(anchored_pct),
        extrapolation_from=(str(first_out.date()) if first_out is not None else None),
        extrapolation_share=float(outside.mean()),
        econ_water_cut_limit=float(wc_limit),
        liquid_cap=float(liquid_cap),
        forecast_start=str(dates[0].date()),
        forecast_end=str(dates[-1].date()),
        april_holdout=holdout_metrics,
    )


if __name__ == "__main__":
    main()
