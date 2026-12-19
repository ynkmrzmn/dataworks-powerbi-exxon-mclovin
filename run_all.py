"""
DataWorks 2026 - ML-assisted history matching and 20-year production forecast.

Runs the six pipeline steps in order and prints a summary of the key results.

    python run_all.py            # run steps 0-5
    python run_all.py --from 3   # resume from step 3 (results of earlier steps are reused)

Before resuming, the run checks that the earlier steps ran in order and that config.py and the
input workbooks have not changed since. Problems the user can fix (missing or duplicate input
files, a file open in Excel, out-of-date results, a full disk, Ctrl+C) are reported as plain
messages instead of Python tracebacks.
"""
import argparse
import errno
import hashlib
import importlib
import sys
import time
import warnings

# Some scikit-learn / joblib combinations (seen on Windows) print a harmless
# "sklearn.utils.parallel.delayed should be used with ..." warning many times.
# This code never changes scikit-learn settings, so nothing is lost by hiding it.
warnings.filterwarnings("ignore", message=r".*sklearn\.utils\.parallel\.delayed.*")
from pathlib import Path

import config as C
from common import OUT, PipelineError, find_file, library_versions, load_metrics, save_metrics

STEPS = [
    (0, "Grid properties (03-08 Train / Validation / Test Cases)", "step0_grid_properties"),
    (1, "Data preparation", "step1_data_preparation"),
    (2, "Forecast model and uncertainty calibration", "step2_forecast_model"),
    (3, "History matching", "step3_history_matching"),
    (4, "Forecast scenarios and template (2008-2028)", "step4_forecast_scenarios"),
    (5, "Charts and Power BI tables", "step5_charts_and_tables"),
]
# Excel files each step reads (every step also depends on config.py). The grid files are left out:
# they may be removed from the folder, and step 0 checks them itself whenever it runs.
STEP_INPUTS = {0: ["intro"], 1: ["intro", "field"], 4: ["template"]}


def input_fingerprint(number):
    """Short content fingerprints of config.py and the Excel files a step reads."""
    files = [Path(C.__file__)] + [find_file(C.FILE_KEYWORDS[k]) for k in STEP_INPUTS.get(number, [])]
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in files}


def check_fresh(finished, start, recorded=None, current=None):
    """Before resuming at `start`, every earlier step must have run, in order, and nothing it read
    (config.py, the input Excel files) may have changed since - otherwise the results may not fit."""
    for j in range(start):
        rerun = "python run_all.py" + (f" --from {j}" if j else "")
        if str(j) not in finished:
            raise PipelineError(f"No record that step {j} has run with this version. Run:  python run_all.py")
        if j > 0 and finished[str(j)] < finished[str(j - 1)]:
            raise PipelineError(f"Step {j}'s results are older than step {j - 1}'s, so they may not fit together. "
                                f"Run:  {rerun}")
        if current is not None:
            then = (recorded or {}).get(str(j))
            if then is None:
                raise PipelineError(f"No record of what step {j} read. Run:  python run_all.py")
            changed = [name for name, h in current(j).items() if then.get(name) != h]
            if changed:
                raise PipelineError(f"{' and '.join(changed)} changed after step {j} ran, so the later results "
                                    f"may be out of date. Run:  {rerun}")


def note_version_change(used, now):
    """Tell the user when the libraries differ from the ones that made the current outputs."""
    if used and used != now:
        diff = ", ".join(f"{k} {used.get(k, '?')} -> {v}" for k, v in now.items() if used.get(k) != v)
        print(f"Note: these versions differ from the run that made the current outputs ({diff}).\n"
              f"      The forecast range should stay about the same; a single template case can shift by up to about 0.5M barrels.")


def main():
    parser = argparse.ArgumentParser(description="DataWorks 2026 pipeline")
    parser.add_argument("--from", dest="start", type=int, default=0, choices=range(0, 6),
                        help="step to start from (default 0)")
    start = parser.parse_args().start
    t_all = time.time()
    number = start
    versions = library_versions()
    try:
        m = load_metrics()
        check_fresh(m.get("step_finished", {}), start, m.get("step_inputs", {}), input_fingerprint)
        note_version_change(m.get("library_versions"), versions)
        for number, name, module in STEPS:
            if number < start:
                continue
            print(f"\n{'#' * 70}\n# STEP {number}: {name}\n{'#' * 70}", flush=True)
            t = time.time()
            fingerprint = input_fingerprint(number)
            importlib.import_module(module).main()
            m = load_metrics()
            finished, inputs = m.get("step_finished", {}), m.get("step_inputs", {})
            finished[str(number)], inputs[str(number)] = time.time(), fingerprint
            save_metrics(step_finished=finished, step_inputs=inputs)
            print(f"(step {number} took {time.time() - t:.0f} s)")
        save_metrics(library_versions=versions)
        (OUT / "requirements_used.txt").write_text(
            f"# Exact versions used by the last run (Python {versions['python']}). For identical results:\n"
            f"#   pip install -r outputs/requirements_used.txt\n"
            + "".join(f"{k}=={v}\n" for k, v in versions.items() if k != "python" and v != "not installed"))
    except PipelineError as problem:
        print(f"\nSTOPPED at step {number}:\n  {problem}")
        sys.exit(1)
    except PermissionError as problem:
        name = Path(problem.filename).name if problem.filename else "an output file"
        print(f"\nSTOPPED at step {number}:\n  Cannot open or write {name} - it is probably open in Excel or "
              f"another program. Close it and run:  python run_all.py --from {number}")
        sys.exit(1)
    except OSError as problem:
        if problem.errno != errno.ENOSPC:
            raise
        print(f"\nSTOPPED at step {number}:\n  The disk is full. Free some space (for example empty "
              f"outputs/backup), then run:  python run_all.py --from {number}")
        sys.exit(1)
    except KeyboardInterrupt:
        print(f"\n\nStopped by you (Ctrl+C) during step {number}. Nothing is broken: the steps before it are "
              f"complete and saved.\n  To carry on:  python run_all.py --from {number}")
        sys.exit(130)

    m = load_metrics()
    print(f"\n{'=' * 70}\nRESULTS SUMMARY ({time.time() - t_all:.0f} s in total)\n{'=' * 70}")
    print(f"Grid files read and checked               : {m['grid_cases_read']} cases, all match their 4 settings")
    print(f"Proxy model accuracy on unseen test cases : {m['proxy_test']:.1%} of peak rate")
    print(f"Best history match                        : {m['match_best']:.1%} (best given case {m['given_case_best']:.1%})")
    print(f"80% range held the truth (unseen tests)   : {m['coverage_test_after']:.0%} "
          f"(oil {m['coverage_test_oil']:.0%}, water {m['coverage_test_water']:.0%}; target 80%)")
    print(f"Extra oil 2008-2028                       : {m['extra_oil_mid']:.1f}M barrels "
          f"(80% range {m['extra_oil_low']:.1f}-{m['extra_oil_high']:.1f}M)")
    print(f"Field's own 2006-08 trend                 : {m['anchored_extra_oil']:.1f}M barrels "
          f"({m['anchored_percentile']:.0%} of the way up the range)")
    print("Deliverable                               : outputs/09_Template_Deliverable_COMPLETED.xlsx")
    print("Charts / Power BI tables                  : outputs/charts/, outputs/dashboard_data.csv")
    print(f"Versions used                             : Python {versions['python']} + outputs/requirements_used.txt")


if __name__ == "__main__":
    main()
