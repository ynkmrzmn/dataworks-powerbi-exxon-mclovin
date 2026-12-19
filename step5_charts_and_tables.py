"""
STEP 5 - CHARTS AND POWER BI TABLES
===================================
outputs/charts/
  01_history_match.png        real field vs the 10 matched parameter sets (1999-2008)
  02_forecast_rates.png       oil and water rates: history and calibrated low/mid/high range
  03_cumulative_oil.png       extra oil by 2028 vs a simple decline curve and the field's own trend
  04_knob_influence.png       influence of each reservoir parameter on production
  05_calibration.png          coverage of the uncertainty range on unseen test cases
  06_water_cut.png            water cut vs the illustrative economic limit
outputs/ (for Power BI; all dates in YYYY-MM-DD form)
  dashboard_data.csv          history and the 10 scenarios in one long table
  template_for_powerbi.csv    the completed template in long form
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, PercentFormatter
from openpyxl import load_workbook

import config as C
from common import CHARTS, OUT, ensure_folders, load_metrics, read_template_dates, require

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE = "#2a78d6"            # model / forecast (validated colour-blind safe with the ink colour)


def style():
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ["Segoe UI", "Arial", "Helvetica", "DejaVu Sans"] if f in available)
    plt.rcParams.update({
        "font.family": font, "font.size": 13,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "legend.frameon": False,
    })


K = FuncFormatter(lambda v, _: f"{v / 1000:.0f}K" if v else "0")
M = FuncFormatter(lambda v, _: f"{v / 1e6:.0f}M" if v else "0")


def title(fig, main, sub):
    fig.text(0.01, 0.98, main, fontsize=17, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 0.915, sub, fontsize=12.5, color=INK2, va="top", linespacing=1.4)


def years(ax, step):
    ax.xaxis.set_major_locator(mdates.YearLocator(step))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def save(fig, name):
    fig.savefig(CHARTS / name, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("  saved", f"outputs/charts/{name}")


def main():
    ensure_folders()
    require([OUT / f for f in ("field_quarterly.csv", "history_match_curves.csv", "forecast_scenarios.csv",
                               "forecast_bands.csv", "scenario_summary.csv", "metrics.json")],
            "Run steps 1-4 first.")
    style()
    met = load_metrics()
    field = pd.read_csv(OUT / "field_quarterly.csv", parse_dates=["date"])
    days = field["date"].diff().dt.days
    field["oil_q"] = (field["oil_cum"].diff() / days).fillna(0)
    field["wat_q"] = (field["water_cum"].diff() / days).fillna(0)
    hm = pd.read_csv(OUT / "history_match_curves.csv", parse_dates=["date"])
    sc = pd.read_csv(OUT / "forecast_scenarios.csv", parse_dates=["date"])
    bd = pd.read_csv(OUT / "forecast_bands.csv", parse_dates=["date"])
    summ = pd.read_csv(OUT / "scenario_summary.csv")
    last = field.iloc[-1]
    hist_oil = met["field_oil_cum_hist"]
    print("Drawing charts...")

    # 1. History match --------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    fig.subplots_adjust(top=0.72, left=0.06, wspace=0.08)
    real = hm[hm["series"] == "Real field"]
    for ax, col, label in [(axes[0], "oil_rate", "Oil rate"), (axes[1], "water_rate", "Water rate")]:
        for name, g in hm[hm["series"] != "Real field"].groupby("series"):
            ax.plot(g["date"], g[col], color=BLUE, lw=1.4, alpha=0.5)
        ax.scatter(real["date"], real[col], s=30, color=INK, edgecolor=SURFACE, linewidth=1.2, zorder=3)
        ax.set_title(label + " (barrels/day)", loc="left", fontsize=14, color=INK)
        ax.yaxis.set_major_formatter(K)
        years(ax, 2)
        ax.set_ylim(0, 17000)
    handles = [plt.Line2D([], [], color=BLUE, lw=2), plt.Line2D([], [], marker="o", ls="", color=INK)]
    fig.legend(handles, ["10 matched reservoir descriptions (proxy model)", "Real field"],
               loc="upper left", bbox_to_anchor=(0.055, 0.83), ncol=2)
    title(fig, "History match: 10 reservoir descriptions reproduce the real field",
          f"Mismatch {met['match_best']:.1%}-{met['match_worst_of_10']:.1%} of peak rate (best of the 100 given cases: "
          f"{met['given_case_best']:.1%}). In 2006-08 the matches give {met['late_oil_bias']:+.0%} oil and "
          f"{met['late_water_bias']:+.0%} water,\nso every forecast starts from the field's actual 2008 values.")
    save(fig, "01_history_match.png")

    # 2. Forecast rates with calibrated range --------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True)
    fig.subplots_adjust(top=0.72, left=0.06, right=0.9, wspace=0.28)
    for ax, hcol, fcol, label in [(axes[0], "oil_q", "oil_rate", "Oil rate"),
                                  (axes[1], "wat_q", "water_rate", "Water rate")]:
        ax.plot(field["date"], field[hcol], color=INK, lw=2.2)
        x = pd.DatetimeIndex([last["date"]]).append(pd.DatetimeIndex(bd["date"]))
        lo = np.r_[last[hcol], bd[f"{fcol}_low"]]
        mid = np.r_[last[hcol], bd[f"{fcol}_mid"]]
        hi = np.r_[last[hcol], bd[f"{fcol}_high"]]
        ax.fill_between(x, lo, hi, color=BLUE, alpha=0.12, lw=0)
        ax.plot(x, mid, color=BLUE, lw=2.2)
        ax.axvline(last["date"], color=AXIS, lw=0.8)
        ax.text(last["date"], 16900, "  forecast", color=MUTED, fontsize=11, va="top")
        ax.annotate(f"{mid[-1]:,.0f}\n({lo[-1]:,.0f}-{hi[-1]:,.0f})", (x[-1], mid[-1]), xytext=(6, 0),
                    textcoords="offset points", color=INK, fontsize=11, va="center")
        ax.set_title(label + " (barrels/day)", loc="left", fontsize=14, color=INK)
        ax.yaxis.set_major_formatter(K)
        years(ax, 5)
        ax.set_ylim(0, 17000)
    handles = [plt.Line2D([], [], color=INK, lw=2.2), plt.Line2D([], [], color=BLUE, lw=2.2),
               plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.12)]
    fig.legend(handles, ["Real field", "Forecast, middle", "80% range (900 futures)"],
               loc="upper left", bbox_to_anchor=(0.055, 0.83), ncol=3)
    title(fig, "20-year forecast: oil keeps declining as water takes over",
          "Labels: 2028 middle value (80% range). Range calibrated on backtests of unseen cases.\n"
          "Total liquid held at today's level (operations assumed unchanged after 2008).")
    save(fig, "02_forecast_rates.png")

    # 3. Cumulative extra oil -------------------------------------------------
    q = met["anchored_extra_oil"]
    fig, ax = plt.subplots(figsize=(14, 6.4))
    fig.subplots_adjust(top=0.76, left=0.07)
    ax.plot(field["date"], field["oil_cum"], color=INK, lw=2.2, label="Real field")
    x = pd.DatetimeIndex([last["date"]]).append(pd.DatetimeIndex(bd["date"]))
    lo, mid, hi = (np.r_[last["oil_cum"], bd[f"oil_cum_{t}"]] for t in ("low", "mid", "high"))
    ax.fill_between(x, lo, hi, color=BLUE, alpha=0.12, lw=0, label="80% range")
    ax.plot(x, mid, color=BLUE, lw=2.2, label="Forecast, middle")
    ax.plot(x, np.r_[last["oil_cum"], bd["oil_cum_field_trend"]], color=INK2, lw=1.4,
            label="If the field keeps its 2006-08 trend")
    nq_oil = pd.read_csv(OUT / "field_next_quarter.csv").iloc[0]["oil_rate"]
    recent = np.log(field["oil_q"].iloc[-8:].values)
    decline = -np.polyfit(np.arange(8), recent, 1)[0]
    fdays = x.to_series().diff().dt.days.values[1:]
    dc = last["oil_cum"] + np.cumsum(nq_oil * np.exp(-decline * np.arange(len(fdays))) * fdays)
    ax.plot(x, np.r_[last["oil_cum"], dc], color=MUTED, lw=1.4, label=f"Simple decline curve ({decline:.1%}/quarter)")
    for val, txt, col in [(hi[-1], f"high +{met['extra_oil_high']:.1f}M", INK2), (mid[-1], f"mid +{met['extra_oil_mid']:.1f}M", INK),
                          (lo[-1], f"low +{met['extra_oil_low']:.1f}M", INK2)]:
        ax.annotate(txt, (x[-1], val), xytext=(6, 0), textcoords="offset points", color=col, fontsize=11, va="center")
    ax.axvline(last["date"], color=AXIS, lw=0.8)
    ax.yaxis.set_major_formatter(M)
    ax.set_ylabel("Total oil produced (barrels)")
    years(ax, 5)
    ax.set_ylim(0, None)
    ax.legend(loc="upper left", fontsize=12)
    title(fig, f"Expected recovery: {met['extra_oil_mid']:.1f} million more barrels by 2028 "
               f"(80% range {met['extra_oil_low']:.1f}-{met['extra_oil_high']:.1f}M)",
          f"The field's own recent trend gives +{q:.1f}M, inside the range ({round(met['anchored_percentile'] * 100):.0f}th percentile). "
          f"A simple decline curve gives +{(dc[-1] - last['oil_cum']) / 1e6:.1f}M.")
    save(fig, "03_cumulative_oil.png")

    # 4. Knob influence ------------------------------------------------------
    inf = pd.Series(met["knob_influence"]).rename(index=C.KNOB_LABELS).sort_values()
    fig, ax = plt.subplots(figsize=(11, 4.4))
    fig.subplots_adjust(top=0.7, left=0.27)
    ax.barh(inf.index, inf.values, height=0.45, color=BLUE)
    for y, v in enumerate(inf.values):
        ax.text(v + 0.01, y, f"{v:.0%}", va="center", color=INK, fontsize=13)
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, inf.max() * 1.15)
    title(fig, "Porosity controls most of the field's behaviour",
          "Share of influence on 1999-2008 production, from the Gaussian Process proxy")
    save(fig, "04_knob_influence.png")

    # 5. Calibration evidence -------------------------------------------------
    vals = [met["coverage_test_before"], met["coverage_test_after"]]
    labels = ["Model spread only", f"Calibrated range (x{met['error_scale']:.2f})"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    fig.subplots_adjust(top=0.7, left=0.27)
    ax.barh(labels[::-1], vals[::-1], height=0.45, color=[BLUE, MUTED])
    for y, v in enumerate(vals[::-1]):
        ax.text(v - 0.015, y, f"{v:.0%}", va="center", ha="right", color="white", fontsize=14, fontweight="bold")
    ax.axvline(C.TARGET_COVERAGE, color=INK2, lw=1)
    ax.text(C.TARGET_COVERAGE, 1.45, f" target {C.TARGET_COVERAGE:.0%}", color=INK2, fontsize=11, va="bottom")
    ax.grid(False)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.tick_params(axis="y", length=0)
    title(fig, "The uncertainty range is honest",
          "How often the 80% range contained the TRUE future, on test cases the model never saw\n"
          "(forecasting 2004/2005/2006 -> 2008)")
    save(fig, "05_calibration.png")

    # 6. Water cut vs economic limit -----------------------------------------
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.subplots_adjust(top=0.76, left=0.07)
    wc_hist = field["wat_q"] / (field["oil_q"] + field["wat_q"]).replace(0, np.nan)
    ax.plot(field["date"], wc_hist, color=INK, lw=2.2, label="Real field")
    x = pd.DatetimeIndex([last["date"]]).append(pd.DatetimeIndex(bd["date"]))
    w0 = wc_hist.iloc[-1]
    ax.fill_between(x, np.r_[w0, bd["water_cut_low"]], np.r_[w0, bd["water_cut_high"]], color=BLUE, alpha=0.12, lw=0,
                    label="80% range")
    ax.plot(x, np.r_[w0, bd["water_cut_mid"]], color=BLUE, lw=2.2, label="Forecast, middle")
    lim = met["econ_water_cut_limit"]
    ax.axhline(lim, color=INK2, lw=1)
    ax.text(field["date"].iloc[2], lim + 0.015, f"Economic limit {lim:.0%} (illustrative: oil USD {C.OIL_PRICE_USD:.0f}/bbl, "
                                               f"lifting USD {C.LIQUID_COST_USD:.0f}/bbl of liquid)", color=INK2, fontsize=11)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Water cut (share of liquid that is water)")
    years(ax, 5)
    ax.legend(loc="center left", fontsize=12)
    n_hit = (summ["economic_limit"] != "after 2028").sum()
    title(fig, "Water cut approaches the economic limit late in the forecast",
          f"{n_hit} of 10 scenarios {'reaches' if n_hit == 1 else 'reach'} it before 2028. Water handling peaks at "
          f"{summ['peak_water_rate'].min():,.0f}-{summ['peak_water_rate'].max():,.0f} barrels a day across the scenarios.")
    save(fig, "06_water_cut.png")

    # Power BI tables ---------------------------------------------------------
    hist = pd.DataFrame({"series": "Real field", "phase": "History", "date": field["date"],
                         "oil_rate": field["oil_q"], "water_rate": field["wat_q"], "oil_cum": field["oil_cum"],
                         "water_cum": field["water_cum"], "gas_cum": field["gas_cum"]})
    fut = sc.assign(series="Scenario " + sc["scenario"].astype(str), phase="Forecast")
    cols = ["series", "phase", "date", "oil_rate", "water_rate", "oil_cum", "water_cum", "gas_cum"]
    board = pd.concat([hist[cols], fut[cols]], ignore_index=True)
    board["water_cut"] = board["water_rate"] / (board["oil_rate"] + board["water_rate"]).replace(0, np.nan)
    board.to_csv(OUT / "dashboard_data.csv", index=False, date_format="%Y-%m-%d")

    wb = load_workbook(OUT / "09_Template_Deliverable_COMPLETED.xlsx", data_only=True)
    rows = []
    for k in range(1, C.N_SCENARIOS + 1):
        ws = wb[f"Case {k}"]
        for r, d in enumerate(read_template_dates(ws)):
            rows.append(dict(case=k, date=d, gas_cum=ws.cell(r + 2, 2).value, oil_cum=ws.cell(r + 2, 3).value,
                             water_cum=ws.cell(r + 2, 4).value))
    pd.DataFrame(rows).to_csv(OUT / "template_for_powerbi.csv", index=False, date_format="%Y-%m-%d")
    print("  saved outputs/dashboard_data.csv, outputs/template_for_powerbi.csv")


if __name__ == "__main__":
    main()
