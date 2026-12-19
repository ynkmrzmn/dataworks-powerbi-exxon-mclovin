"""
TESTS - run with:   python -m pytest -q
The first group tests the building blocks (fast, no data needed).
The second group checks the finished outputs (skipped until run_all.py has been run).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook, load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C                                   # noqa: E402
import common as cm                                  # noqa: E402

OUT = cm.OUT


# ---------- building blocks ----------
@pytest.mark.parametrize("method", ["oil", "liquid"])
def test_prediction_round_trip(method):
    """Turning two quarters into a 'change' and applying it again must give back the second quarter."""
    rng = np.random.default_rng(0)
    oil, wat = rng.uniform(2000, 15000, 50), rng.uniform(100, 9000, 50)
    oil2, wat2 = oil * rng.uniform(0.9, 1.0, 50), wat * rng.uniform(1.0, 1.1, 50)
    y = np.array([cm.make_targets(method, o, w, o2, w2, 91.0) for o, w, o2, w2 in zip(oil, wat, oil2, wat2)])
    o_back, w_back = cm.take_step(method, y, oil, wat, 91.0)
    assert np.allclose(o_back, oil2, rtol=1e-6) and np.allclose(w_back, wat2, rtol=1e-6)


def test_physical_limits():
    """Water cut never falls; liquid never exceeds the cap."""
    oil, wat = np.array([5000.0]), np.array([8000.0])
    pred = np.array([[0.5, -1.0]])                    # liquid +65%, water cut trying to fall
    o2, w2 = cm.take_step("liquid", pred, oil, wat, 91.0, liquid_cap=13000.0)
    assert o2 + w2 <= 13000.0 + 1e-6
    assert w2 / (o2 + w2) >= wat / (oil + wat) - 1e-9


def test_find_file_refuses_duplicates(tmp_path):
    (tmp_path / "01 Introduction.xlsx").write_bytes(b"x")
    (tmp_path / "01 Introduction (1).xlsx").write_bytes(b"x")
    with pytest.raises(cm.PipelineError, match="keep only one"):
        cm.find_file("introduction", root=tmp_path)


def test_find_file_ignores_excel_lock_files(tmp_path):
    (tmp_path / "01_Introduction.xlsx").write_bytes(b"x")
    (tmp_path / "~$01_Introduction.xlsx").write_bytes(b"x")
    assert cm.find_file("introduction", root=tmp_path).name == "01_Introduction.xlsx"


def test_template_dates_are_read_as_us_format():
    wb = Workbook()
    ws = wb.active
    ws["A1"], ws["A2"], ws["A3"] = "Date", "04/01/2008", "10/01/2008"
    assert list(cm.read_template_dates(ws)) == [pd.Timestamp("2008-04-01"), pd.Timestamp("2008-10-01")]


def test_locked_file_gives_a_clear_message(tmp_path, monkeypatch):
    wb = Workbook()
    monkeypatch.setattr(wb, "save", lambda path: (_ for _ in ()).throw(PermissionError()))
    with pytest.raises(cm.PipelineError, match="open in Excel"):
        cm.safe_save_workbook(wb, tmp_path / "out.xlsx")


# ---------- finished outputs ----------
DELIVERABLE = OUT / "09_Template_Deliverable_COMPLETED.xlsx"
needs_outputs = pytest.mark.skipif(not DELIVERABLE.exists(), reason="run python run_all.py first")


@needs_outputs
def test_template_is_complete_and_consistent():
    wb = load_workbook(DELIVERABLE, data_only=True)
    metrics = cm.load_metrics()
    finals = []
    for k in range(1, C.N_SCENARIOS + 1):
        ws = wb[f"Case {k}"]
        n = len(cm.read_template_dates(ws))
        values = np.array([[ws.cell(r, c).value for c in (2, 3, 4)] for r in range(2, n + 2)], dtype=float)
        assert not np.isnan(values).any(), f"empty cells on Case {k}"
        assert (np.diff(values, axis=0) >= 0).all(), f"running totals fall on Case {k}"
        assert values[0, 1] > metrics["field_oil_cum_hist"], "forecast must start above the real 2008 total"
        finals.append(values[-1, 1])
    assert finals == sorted(finals), "Case 1 -> 10 should go from lowest to highest oil"


@needs_outputs
def test_uncertainty_is_calibrated():
    m = cm.load_metrics()
    assert 0.70 <= m["coverage_test_after"] <= 0.90
    assert m["extra_oil_low"] < m["anchored_extra_oil"] < m["extra_oil_high"]


@needs_outputs
def test_powerbi_tables_use_unambiguous_dates():
    df = pd.read_csv(OUT / "template_for_powerbi.csv")
    assert df["date"].iloc[0] == "2008-04-01"


@pytest.mark.skipif(not (OUT / "grid_checks.csv").exists(), reason="run python run_all.py first")
def test_grid_files_were_read_and_match_the_settings():
    checks = pd.read_csv(OUT / "grid_checks.csv")
    assert checks["all_ok"].all()
    if C.REQUIRE_ALL_GRID_CASES:
        assert sorted(checks["case"]) == list(C.ALL_CASES)


def test_scenario_choice_is_the_same_on_every_computer():
    """Tiny rounding differences (like between two laptops) must not change which futures are picked."""
    rng = np.random.default_rng(1)
    oil = 5.5e7 + rng.normal(0, 3e6, 900)
    wat = 8.0e7 + rng.normal(0, 6e6, 900)
    first = cm.pick_scenarios(oil, wat, C.SCENARIO_PERCENTILES)
    for _ in range(20):
        noise = 1 + rng.normal(0, 1e-9, 900)
        assert cm.pick_scenarios(oil * noise, wat * noise, C.SCENARIO_PERCENTILES) == first
    assert list(oil[first]) == sorted(oil[first]), "Case 1 -> 10 must go from lowest to highest oil"


def test_out_of_date_results_are_caught():
    import run_all
    run_all.check_fresh({"0": 1, "1": 2, "2": 3, "3": 4}, start=4)            # in order: fine
    with pytest.raises(cm.PipelineError, match="--from 1"):
        run_all.check_fresh({"0": 9, "1": 2, "2": 3, "3": 4}, start=4)        # step 0 rerun later
    with pytest.raises(cm.PipelineError, match="No record"):
        run_all.check_fresh({}, start=2)


def test_template_layout_changes_are_caught():
    def sheet(*dates):
        ws = Workbook().active
        ws["A1"] = "Date"
        for r, d in enumerate(dates, start=2):
            ws.cell(r, 1, d)
        return ws
    assert len(cm.read_template_dates(sheet("04/01/2008", "07/01/2008", None, None))) == 2   # blank rows at the end: fine
    assert cm.read_template_dates(sheet("2008-04-01"))[0] == pd.Timestamp("2008-04-01")        # ISO text: fine
    with pytest.raises(cm.PipelineError, match="Blank row"):
        cm.read_template_dates(sheet("04/01/2008", None, "10/01/2008"))
    with pytest.raises(cm.PipelineError, match="Cannot read"):
        cm.read_template_dates(sheet("04/01/2008", "1st July 2008"))
    with pytest.raises(cm.PipelineError, match="backwards"):
        cm.read_template_dates(sheet("04/01/2008", "07/01/2008", "07/01/2007"))


def test_damaged_metrics_gives_a_plain_message(tmp_path, monkeypatch):
    monkeypatch.setattr(cm, "OUT", tmp_path)
    cm.save_metrics(a=1)
    cm.save_metrics(b=2)
    assert cm.load_metrics() == {"a": 1, "b": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["metrics.json"], "no temporary file may be left behind"
    (tmp_path / "metrics.json").write_text('{"a": 1, "b"')
    with pytest.raises(cm.PipelineError, match="damaged"):
        cm.load_metrics()


def test_changed_inputs_are_caught():
    import run_all
    done = {"0": 1, "1": 2, "2": 3, "3": 4}
    then = {j: {"config.py": "aaa"} for j in done}
    run_all.check_fresh(done, 4, then, lambda j: {"config.py": "aaa"})                       # nothing changed
    with pytest.raises(cm.PipelineError, match="config.py changed after step 0"):
        run_all.check_fresh(done, 4, then, lambda j: {"config.py": "bbb"})
    with pytest.raises(cm.PipelineError, match="No record of what step 0 read"):
        run_all.check_fresh(done, 4, {}, lambda j: {"config.py": "aaa"})


def test_library_versions_are_recorded():
    v = cm.library_versions()
    assert v["python"].count(".") == 2 and v["scikit-learn"] != "not installed"
