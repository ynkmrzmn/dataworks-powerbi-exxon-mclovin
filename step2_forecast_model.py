"""
STEP 2 - FORECAST MODEL AND UNCERTAINTY CALIBRATION
===================================================
The model learns how production changes from one quarter to the next, given the current
state (rates, cumulative production, share of oil in place produced, reservoir parameters).
Applied 80 times in succession, it produces a 20-year forecast.

  Cases 1-70: training      Cases 71-85: validation      Cases 86-100: test

A. Two model designs are compared on validation backtests (forecasts made from 2004, 2005 and
   2006 using only earlier data, scored against the simulated outcome to 2008):
     "oil":    predicts the change in oil rate and in water cut
     "liquid": predicts the change in total liquid and the water-cut rise per barrel of oil
B. 20-year check from January 2008: the "liquid" design keeps total liquid near its current
   level, whereas the "oil" design lets it grow without limit, so "liquid" is used.
C. Error samples: in every backtest, the systematic drift between the model and the true
   future is measured per case. These 90 samples describe the forecast uncertainty.
D. Calibration: the samples are widened until the P10-P90 range contains the truth 80% of the
   time on validation cases; the result is then verified on the unseen test cases.
E. The final 10 models are trained on all 100 cases (bootstrap resamples).

Outputs: models/forecaster.joblib, models/error_samples.csv, outputs/metrics.json
"""
import numpy as np
import pandas as pd
import joblib

import config as C
from common import (MODELS, Data, build_training_set, ensure_folders, new_model,
                    one_step_residuals, roll_forward, save_metrics)


def start_values(data, cases, t0):
    O = np.array([data.oil[c] for c in cases])
    W = np.array([data.wat[c] for c in cases])
    K = np.array([data.knobs[c] for c in cases])
    cum_o = (O[:, :t0 + 1] * data.days[:t0 + 1]).sum(1)
    cum_w = (W[:, :t0 + 1] * data.days[:t0 + 1]).sum(1)
    cap = O[:, t0] + W[:, t0]                                # operations unchanged -> liquid cannot grow
    return O, W, K, cum_o, cum_w, cap


def backtest(data, method, train_cases, test_cases, origin):
    """Train only on data before `origin`, forecast test cases to the end of history."""
    t0 = data.t_of(origin)
    model = new_model().fit(*build_training_set(data, method, train_cases, t0))
    test_cases = list(test_cases)
    O, W, K, co, cw, cap = start_values(data, test_cases, t0)
    fd = data.days[t0 + 1:]
    po, pw = roll_forward(model, method, K, O[:, t0], W[:, t0], co, cw, fd, liquid_cap=cap)
    true_o, true_w = (O[:, t0 + 1:] * fd).sum(1), (W[:, t0 + 1:] * fd).sum(1)
    err_o = np.abs((po * fd).sum(1) - true_o) / true_o
    err_w = np.abs((pw * fd).sum(1) - true_w) / true_w
    # systematic error per case: average (actual - predicted) change along the TRUE future path
    drift = np.array([one_step_residuals(model, method, data.knobs[c], data.oil[c], data.wat[c],
                                         data.days, t0, data.n_t - 1).mean(0) for c in test_cases])
    return model, err_o.mean(), err_w.mean(), drift


def coverage(data, model, cases, origin, samples, scales, leave_out=None):
    """Share of cases whose true future lies inside the forecast P10-P90, for each scale."""
    t0 = data.t_of(origin)
    cases = list(cases)
    O, W, K, co, cw, cap = start_values(data, cases, t0)
    fd = data.days[t0 + 1:]
    rows, tags = [], []
    for i, c in enumerate(cases):
        S = samples[samples["case"] != c] if leave_out else samples
        E = S[["d_liquid", "d_slope"]].values
        E = E - E.mean(0)                                    # keep the spread, not the old bias
        for a in scales:
            rows.append((np.full(len(E), i), a * E))
            tags += [(i, a)] * len(E)
    idx = np.concatenate([r[0] for r in rows])
    delta = np.vstack([r[1] for r in rows])
    po, pw = roll_forward(model, C.FORECAST_METHOD, K[idx], O[idx, t0], W[idx, t0], co[idx], cw[idx], fd,
                          delta=delta, liquid_cap=cap[idx])
    res = pd.DataFrame(tags, columns=["i", "scale"])
    res["oil"], res["wat"] = (po * fd).sum(1), (pw * fd).sum(1)
    true_o, true_w = (O[:, t0 + 1:] * fd).sum(1), (W[:, t0 + 1:] * fd).sum(1)
    out = []
    for (i, a), g in res.groupby(["i", "scale"]):
        lo, hi = np.percentile(g["oil"], [10, 90])
        lw, hw = np.percentile(g["wat"], [10, 90])
        out.append(dict(scale=a, oil_in=lo <= true_o[i] <= hi, wat_in=lw <= true_w[i] <= hw,
                        width=(hi - lo) / np.median(g["oil"])))
    return pd.DataFrame(out)


def main():
    ensure_folders()
    data = Data()
    print("Training and backtesting (2-3 minutes)...")
    print("\n================ STEP 2 RESULTS ================")

    # A. Design comparison on validation backtests
    print("A. VALIDATION backtests (train 1-70, forecast 71-85 to Jan 2008): error in total oil / water")
    val_models, val_drift, design_errors = {}, [], {}
    for method in ["oil", "liquid"]:
        parts = []
        for og in C.BACKTEST_ORIGINS:
            model, eo, ew, drift = backtest(data, method, C.TRAIN, C.VALID, og)
            design_errors[f"{method}_{og[:4]}"] = (eo, ew)
            parts.append(f"from {og[:4]}: oil {eo:5.1%}, water {ew:5.1%}")
            if method == C.FORECAST_METHOD:
                val_models[og] = model
                val_drift.append(pd.DataFrame({"case": list(C.VALID), "origin": og, "set": "validation",
                                               "d_liquid": drift[:, 0], "d_slope": drift[:, 1]}))
        print(f"   '{method:6s}': " + " | ".join(parts))

    # B. 20-year check from the field's January 2008 state (no later data is used)
    last_hist = pd.Timestamp(data.dates.iloc[-1])
    future = pd.date_range(last_hist + pd.DateOffset(months=3), periods=80, freq="QS-JAN")
    fdays = pd.DatetimeIndex([last_hist]).append(future).to_series().diff().dt.days.to_numpy(dtype=float)[1:]
    start_oil, start_water = float(data.field_oil[-1]), float(data.field_wat[-1])
    cum_oil, cum_water = float(data.field["oil_cum"].iloc[-1]), float(data.field["water_cum"].iloc[-1])
    start_liquid = start_oil + start_water
    print("B. 20-YEAR SANITY CHECK (Jan 2008 -> Jan 2028):")
    for method in ["oil", "liquid"]:
        m = new_model().fit(*build_training_set(data, method, C.ALL_CASES, data.n_t - 1))
        po, pw = roll_forward(m, method, data.knob_table.median().values, start_oil, start_water, cum_oil,
                              cum_water, fdays, liquid_cap=start_liquid if method == "liquid" else None)
        print(f"   '{method:6s}': 2028 liquid {po[0, -1] + pw[0, -1]:,.0f} b/d (Jan 2008: {start_liquid:,.0f})")
    print(f"   -> using '{C.FORECAST_METHOD}'")

    # C. Test backtests + error samples from the unseen test cases
    print("C. TEST backtests (train 1-85, forecast 86-100 to Jan 2008):")
    test_models, test_drift, test_errors = {}, [], {}
    for og in C.BACKTEST_ORIGINS:
        model, eo, ew, drift = backtest(data, C.FORECAST_METHOD, list(C.TRAIN) + list(C.VALID), C.TEST, og)
        test_models[og] = model
        test_errors[og[:4]] = (eo, ew)
        test_drift.append(pd.DataFrame({"case": list(C.TEST), "origin": og, "set": "test",
                                        "d_liquid": drift[:, 0], "d_slope": drift[:, 1]}))
        print(f"   from {og[:4]}: oil error {eo:5.1%}, water error {ew:5.1%}")
    samples = pd.concat(val_drift + test_drift, ignore_index=True)
    samples.to_csv(MODELS / "error_samples.csv", index=False)

    # D. Calibrate the width on validation, verify on test
    val_samples = samples[samples["set"] == "validation"]
    cal = pd.concat([coverage(data, val_models[og], C.VALID, og, val_samples, C.ERROR_SCALES, leave_out=True)
                     for og in C.BACKTEST_ORIGINS])
    cal_sum = cal.groupby("scale")[["oil_in", "wat_in", "width"]].agg({"oil_in": "mean", "wat_in": "mean", "width": "median"})
    cal_sum["both"] = (cal_sum["oil_in"] + cal_sum["wat_in"]) / 2
    scale = float((cal_sum["both"] - C.TARGET_COVERAGE).abs().idxmin())
    chk = pd.concat([coverage(data, test_models[og], C.TEST, og, val_samples, [1.0, scale])
                     for og in C.BACKTEST_ORIGINS])
    chk_sum = chk.groupby("scale")[["oil_in", "wat_in"]].mean()
    print("D. UNCERTAINTY CALIBRATION (does the P10-P90 range contain the true answer?)")
    print(f"   validation: widening x{scale:.2f} gives {cal_sum.loc[scale, 'both']:.0%} (target {C.TARGET_COVERAGE:.0%})")
    print(f"   TEST (unseen): before {chk_sum.loc[1.0].mean():.0%} -> after {chk_sum.loc[scale].mean():.0%} "
          f"(oil {chk_sum.loc[scale, 'oil_in']:.0%}, water {chk_sum.loc[scale, 'wat_in']:.0%})")

    # E. Final models on all 100 cases (bootstrap resamples)
    rng = np.random.default_rng(C.SEED)
    final_models = []
    for i in range(C.N_MODELS):
        sample = rng.choice(np.array(list(C.ALL_CASES)), size=len(C.ALL_CASES), replace=True)
        final_models.append(new_model(seed=i).fit(*build_training_set(data, C.FORECAST_METHOD, sample, data.n_t - 1)))
    X_all, _ = build_training_set(data, C.FORECAST_METHOD, C.ALL_CASES, data.n_t - 1)
    joblib.dump({"method": C.FORECAST_METHOD, "error_scale": scale, "models": final_models,
                 "train_min": X_all.min(0), "train_max": X_all.max(0)}, MODELS / "forecaster.joblib", compress=3)
    print(f"E. Final {C.N_MODELS} models trained on all 100 cases ({len(X_all):,} examples)")
    print("Saved models/forecaster.joblib, models/error_samples.csv")

    save_metrics(
        backtest_val={k: [round(v[0], 4), round(v[1], 4)] for k, v in design_errors.items()},
        backtest_test={k: [round(v[0], 4), round(v[1], 4)] for k, v in test_errors.items()},
        error_scale=scale,
        calibration_val={str(k): round(v, 3) for k, v in cal_sum["both"].items()},
        coverage_test_before=round(float(chk_sum.loc[1.0].mean()), 3),
        coverage_test_after=round(float(chk_sum.loc[scale].mean()), 3),
        coverage_test_oil=round(float(chk_sum.loc[scale, "oil_in"]), 3),
        coverage_test_water=round(float(chk_sum.loc[scale, "wat_in"]), 3),
    )


if __name__ == "__main__":
    main()
