"""
STEP 3 - HISTORY MATCHING
=========================
Finds reservoir parameter combinations that reproduce the real field's 1999-2008 production.
1. Proxy model: maps the four parameters to quarterly oil and water rates. A Random Forest and
   a Gaussian Process are compared on validation cases and the better one is used.
2. Search: 50,000 combinations are evaluated with the proxy and the best 20 are refined with
   an optimiser.
3. Selection: the best 1% are grouped into 10 clusters (weighted by each parameter's
   influence) and the best match of each cluster is kept: 10 good and diverse matches.
Parameter ranges are those spanned by the 100 cases in 01 Introduction.

Outputs: outputs/matched_knobs.csv, outputs/history_match_curves.csv, models/proxy.joblib
"""
import warnings
import numpy as np
import pandas as pd
import joblib
from scipy.optimize import minimize
from scipy.stats import qmc
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

import config as C
from common import MODELS, OUT, Data, ensure_folders, save_metrics

# The Gaussian Process warns when a knob has almost NO effect on production. That is a
# finding, not an error: it is reported as "knob influence" instead.
warnings.filterwarnings("ignore", category=ConvergenceWarning)
FIRST_T = 4    # Jan 1999 = first producing quarter (simulator convention)


def make_gp():
    kernel = ConstantKernel(1.0) * Matern(length_scale=[0.5] * 4, nu=2.5) + WhiteKernel(1e-3)
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=3, random_state=0)


def make_rf():
    return RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)


def main():
    ensure_folders()
    data = Data()
    low, high = data.knob_low, data.knob_high
    hist_dates = data.dates.iloc[FIRST_T:].reset_index(drop=True)
    n_q = len(hist_dates)

    def curve(c):
        return np.r_[data.oil[c][FIRST_T:], data.wat[c][FIRST_T:]]

    field_curve = np.r_[data.field_oil[FIRST_T:], data.field_wat[FIRST_T:]][None, :]
    oil_scale, wat_scale = data.field_oil.max(), data.field_wat.max()

    def scale(k):
        return (np.atleast_2d(k) - low) / (high - low)

    def stack(cases):
        cases = list(cases)
        return scale(np.array([data.knobs[c] for c in cases])), np.array([curve(c) for c in cases])

    def curve_error(pred, truth):
        eo = np.sqrt(np.mean((pred[:, :n_q] - truth[:, :n_q]) ** 2, axis=1)) / oil_scale
        ew = np.sqrt(np.mean((pred[:, n_q:] - truth[:, n_q:]) ** 2, axis=1)) / wat_scale
        return (eo + ew) / 2

    print("Training proxy models and searching (about 15 seconds)...")
    print("\n================ STEP 3 RESULTS ================")
    Xva, Yva = stack(C.VALID)
    Xte, Yte = stack(C.TEST)
    scores = {}
    for name, make in [("Random Forest", make_rf), ("Gaussian Process", make_gp)]:
        scores[name] = curve_error(make().fit(*stack(C.TRAIN)).predict(Xva), Yva).mean()
    best_name = min(scores, key=scores.get)
    make_best = make_gp if best_name == "Gaussian Process" else make_rf
    test_err = curve_error(make_best().fit(*stack(list(C.TRAIN) + list(C.VALID))).predict(Xte), Yte).mean()
    print("PROXY accuracy (error as % of peak rate): " +
          " | ".join(f"{n} {s:.1%}" for n, s in scores.items()) + f"  -> {best_name}; test cases {test_err:.1%}")

    proxy = make_best().fit(*stack(C.ALL_CASES))
    joblib.dump({"model": proxy, "knobs": C.KNOBS, "low": low, "high": high}, MODELS / "proxy.joblib")

    def mismatch(u):
        return curve_error(proxy.predict(np.atleast_2d(u)), field_curve)

    samples = qmc.LatinHypercube(d=4, seed=0).random(C.N_SAMPLES)
    miss = np.concatenate([mismatch(chunk) for chunk in np.array_split(samples, 25)])
    starts = samples[np.argsort(miss)[:C.N_REFINE]]
    refined = [minimize(lambda u: mismatch(u)[0], s, method="L-BFGS-B", bounds=[(0, 1)] * 4) for s in starts]
    samples = np.vstack([samples] + [r.x for r in refined])
    miss = np.r_[miss, [r.fun for r in refined]]

    if best_name == "Gaussian Process":
        ls = proxy.kernel_.k1.k2.length_scale                     # large = knob barely matters
        influence = (1 / ls) / (1 / ls).sum()
    else:
        influence = np.full(4, 0.25)
    good = np.argsort(miss)[: int(len(miss) * C.GOOD_FRACTION)]
    groups = KMeans(n_clusters=C.N_SCENARIOS, n_init=10, random_state=0).fit_predict(samples[good] * influence)
    chosen = sorted([good[groups == g][np.argmin(miss[good][groups == g])] for g in range(C.N_SCENARIOS)],
                    key=lambda i: miss[i])

    matched = pd.DataFrame(low + samples[chosen] * (high - low), columns=C.KNOBS)
    matched.insert(0, "match", range(1, C.N_SCENARIOS + 1))
    matched["mismatch_pct"] = miss[chosen] * 100
    matched.to_csv(OUT / "matched_knobs.csv", index=False)

    pred = proxy.predict(samples[chosen])
    rows = [pd.DataFrame({"series": f"Match {k + 1}", "date": hist_dates,
                          "oil_rate": pred[k, :n_q], "water_rate": pred[k, n_q:]}) for k in range(C.N_SCENARIOS)]
    rows.append(pd.DataFrame({"series": "Real field", "date": hist_dates,
                              "oil_rate": data.field_oil[FIRST_T:], "water_rate": data.field_wat[FIRST_T:]}))
    pd.concat(rows).to_csv(OUT / "history_match_curves.csv", index=False)

    # Where does the match fall short? Compare the last 2 years (2006-2008).
    late = hist_dates >= hist_dates.iloc[-1] - pd.DateOffset(years=2)
    oil_bias = (pred[:, :n_q][:, late.values].mean(1) / data.field_oil[FIRST_T:][late.values].mean() - 1).mean()
    wat_bias = (pred[:, n_q:][:, late.values].mean(1) / data.field_wat[FIRST_T:][late.values].mean() - 1).mean()
    sim_best = min(curve_error(curve(c)[None, :], field_curve)[0] for c in C.ALL_CASES)

    print(f"Best of the 100 given cases: mismatch {sim_best:.1%} | best combination found: {miss.min():.1%}")
    show = matched.copy()
    show["mismatch_pct"] = show["mismatch_pct"].map("{:.1f}%".format)
    print(show.round({"fault_trans": 3, "poro_mult": 3, "perm_mult": 2, "aquifer_pv": 1}).to_string(index=False))
    print("Knob influence on 1999-2008 production: " +
          ", ".join(f"{C.KNOB_LABELS[k]} {v:.0%}" for k, v in zip(C.KNOBS, influence)))
    print(f"Last 2 years: matches give {oil_bias:+.0%} oil and {wat_bias:+.0%} water vs the real field "
          f"(no knob combination reproduces it -> the forecast starts from the field's ACTUAL 2008 state)")
    print("Saved outputs/matched_knobs.csv, history_match_curves.csv, models/proxy.joblib")
    save_metrics(proxy_model=best_name, proxy_val_rf=scores["Random Forest"], proxy_val_gp=scores["Gaussian Process"],
                 proxy_test=test_err, match_best=miss.min(), match_worst_of_10=miss[chosen].max(),
                 given_case_best=sim_best,
                 knob_influence={k: round(float(v), 4) for k, v in zip(C.KNOBS, influence)},
                 late_oil_bias=oil_bias, late_water_bias=wat_bias)


if __name__ == "__main__":
    main()
