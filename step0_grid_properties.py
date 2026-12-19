"""
STEP 0 - GRID PROPERTIES
========================
Reads the 3D grid workbooks (03-08 Train / Validation / Test Cases). Each workbook holds one
sheet per simulation case; each sheet lists the 53 x 55 x 31 grid blocks with their rock
properties and initial pressure and saturations.

For every case this step
  1. measures the reservoir: pore volume, oil-filled pore volume (oil in place), water-filled
     pore volume, pore-volume-weighted permeability of the oil zone and initial pressure;
  2. checks the grid against the case's four parameters in 01 Introduction:
       porosity of every block      = reference case x porosity-multiplier ratio
       permeability in its region   = reference case x permeability-multiplier ratio
       initial pressure and saturations identical in every case;
  3. records the oil in place per unit porosity multiplier, which step 2 uses to express
     production as a share of the oil in place.

Reading the workbooks takes several minutes, so the measurements are saved and reused while
the inputs are unchanged. If the grid workbooks are absent, the saved measurements are used.

Outputs: outputs/grid_features.csv, outputs/grid_checks.csv
"""
import time

import numpy as np
import pandas as pd

import config as C
from common import OUT, PipelineError, ensure_folders, find_file, find_files, load_metrics, save_metrics

COL = {
    "porv": "Pore Volume (PORV)", "poro": "Porosity (PORO)", "permx": "Permeability I (PERMX)",
    "soil": "Oil Saturation (SOIL)", "swat": "Water Saturation (SWAT)", "pressure": "Pressure (PRESSURE)",
}


def read_case_sheets(path):
    """Yield (case number, table) for each 'Case N' sheet. Uses python-calamine (fast) when
    installed, otherwise openpyxl (works, but much slower on these 300 MB files)."""
    try:
        from python_calamine import CalamineWorkbook
        wb = CalamineWorkbook.from_path(str(path))
        sheets = ((name, wb.get_sheet_by_name(name).to_python()) for name in wb.sheet_names)
    except ImportError:
        from openpyxl import load_workbook
        print("    (python-calamine not installed - reading with openpyxl, this is slow)")
        wb = load_workbook(path, read_only=True, data_only=True)
        sheets = ((ws.title, list(ws.iter_rows(values_only=True))) for ws in wb.worksheets)
    for name, rows in sheets:
        if not name.strip().lower().startswith("case"):
            continue
        header = [str(h).strip() for h in rows[0]]
        missing = [c for c in COL.values() if c not in header]
        if missing:
            raise PipelineError(f"{path.name} / {name}: missing columns {missing}")
        idx = [header.index(c) for c in COL.values()]
        data = np.array([[r[i] for i in idx] for r in rows[1:]], dtype=float)
        yield int(name.lower().replace("case", "").strip()), pd.DataFrame(data, columns=list(COL))


def sheet_cases(path):
    """Case numbers in a workbook, from its sheet names only (fast: no cell data is read)."""
    try:
        from python_calamine import CalamineWorkbook
        names = CalamineWorkbook.from_path(str(path)).sheet_names
    except ImportError:
        from openpyxl import load_workbook
        names = load_workbook(path, read_only=True).sheetnames
    return [int(n.lower().replace("case", "").strip()) for n in names if n.strip().lower().startswith("case")]


def fingerprint(paths):
    return [[p.name, p.stat().st_size, int(p.stat().st_mtime)] for p in paths]


def main():
    ensure_folders()
    files = []
    for kw in C.GRID_KEYWORDS:
        files += find_files(kw)
    files = sorted(set(files))
    if not files:
        saved, checked = OUT / "grid_features.csv", OUT / "grid_checks.csv"
        if saved.exists() and checked.exists():
            feats = pd.read_csv(saved)
            if not pd.read_csv(checked)["all_ok"].all():
                raise PipelineError("The saved grid checks (outputs/grid_checks.csv) show a problem - "
                                    "put the grid files back and run again.")
            per_poro = feats["oil_pore_volume"] / feats["poro_mult"]
            print(f"Grid files are not in this folder - using the measurements saved when they were last read "
                  f"({len(feats)} cases, outputs/grid_features.csv and grid_checks.csv).")
            save_metrics(grid_cases_read=int(len(feats)), grid_checks_passed=True,
                         oil_pore_volume_per_poro=float(per_poro.mean()),
                         oil_pore_volume_cv=float(per_poro.std() / per_poro.mean()),
                         grid_active_cells=int(feats["active_cells"].iloc[0]))
            return
        raise PipelineError("No grid files found, and no saved grid measurements in outputs/ "
                            "(grid_features.csv, grid_checks.csv). Either put all six 03-08 grid files "
                            "inside this folder, or keep the outputs folder that came with the code.")
    # Quick scan of sheet names: catch duplicate or missing cases before minutes of reading
    seen = {}
    for path in files:
        for case in sheet_cases(path):
            if case in seen:
                raise PipelineError(f"Case {case} appears in both {seen[case]} and {path.name} - keep one copy.")
            seen[case] = path.name
    missing = sorted(set(C.ALL_CASES) - set(seen))
    if missing and C.REQUIRE_ALL_GRID_CASES:
        listed = ", ".join(map(str, missing[:10])) + (f" and {len(missing) - 10} more" if len(missing) > 10 else "")
        raise PipelineError(f"The grid files do not contain cases {listed}. Add the missing 03-08 file(s) to this folder.")
    print(f"Found {len(files)} grid files with {len(seen)} cases" + (f" ({len(missing)} missing)" if missing else ""))

    out_csv = OUT / "grid_features.csv"
    key = fingerprint(files + [find_file(C.FILE_KEYWORDS["intro"])])     # grid files + 01 Introduction
    if out_csv.exists() and load_metrics().get("grid_fingerprint") == key:
        feats = pd.read_csv(out_csv)
        print(f"Grid files already read ({len(feats)} cases) - reusing outputs/grid_features.csv "
              f"(delete it to read the files again).")
        return

    knobs = pd.read_excel(find_file(C.FILE_KEYWORDS["intro"]), sheet_name="Uncertainty Values")
    knobs["case"] = knobs["Item"].astype(str).str.replace("Case", "").str.strip().astype(int)
    knobs = knobs.set_index("case").rename(columns={"Porosity Multiplier": "poro_mult",
                                                    "Permeability Multiplier": "perm_mult"})

    print(f"Reading {len(files)} grid files (a few minutes; about 20 cases per file)...")
    feats, checks, ref = [], [], None
    t0 = time.time()
    for path in files:
        t = time.time()
        n_file = 0
        for case, g in read_case_sheets(path):
            n_file += 1
            active = g["porv"] > 0
            a = g[active]
            oil = a["soil"] > 0
            feats.append(dict(
                case=case, file=path.name, active_cells=int(active.sum()), oil_cells=int(oil.sum()),
                pore_volume=a["porv"].sum(), oil_pore_volume=(a["porv"] * a["soil"]).sum(),
                water_pore_volume=(a["porv"] * a["swat"]).sum(),
                mean_perm_oil_zone=np.average(a.loc[oil, "permx"], weights=a.loc[oil, "porv"]),
                start_pressure_oil_zone=np.average(a.loc[oil, "pressure"], weights=a.loc[oil, "porv"]),
            ))
            # ---- checks against the 4 settings, relative to the first case read ----
            if ref is None:
                ref = dict(case=case, active=active.values, poro=g["poro"].values, permx=g["permx"].values,
                           dyn=g[["pressure", "soil", "swat"]].values)
            m = ref["active"]
            want_poro = knobs.loc[case, "poro_mult"] / knobs.loc[ref["case"], "poro_mult"]
            want_perm = knobs.loc[case, "perm_mult"] / knobs.loc[ref["case"], "perm_mult"]
            r_poro = g["poro"].values[m] / ref["poro"][m]
            r_perm = g["permx"].values[m] / ref["permx"][m]
            perm_ok = np.isclose(r_perm, want_perm, rtol=2e-3) | np.isclose(r_perm, 1.0, rtol=2e-3)
            checks.append(dict(
                case=case,
                same_grid=bool((active.values == m).all()),
                porosity_matches=bool(np.allclose(r_poro, want_poro, rtol=2e-3)),
                permeability_matches=bool(perm_ok.mean() > 0.999),
                same_starting_state=bool(np.allclose(g[["pressure", "soil", "swat"]].values[m], ref["dyn"][m], atol=1e-4)),
            ))
        print(f"  {path.name}: {n_file} cases ({time.time() - t:.0f} s)")

    feats = pd.DataFrame(feats).sort_values("case")
    checks = pd.DataFrame(checks).sort_values("case")
    checks["all_ok"] = checks[["same_grid", "porosity_matches", "permeability_matches", "same_starting_state"]].all(axis=1)
    if not checks["all_ok"].all():
        bad = checks.loc[~checks["all_ok"], "case"].tolist()
        raise PipelineError(f"Grid of case(s) {bad} does not match 01 Introduction - see outputs/grid_checks.csv.")

    feats = feats.merge(knobs[["poro_mult"]], left_on="case", right_index=True)
    per_poro = feats["oil_pore_volume"] / feats["poro_mult"]
    feats.to_csv(OUT / "grid_features.csv", index=False)
    checks.to_csv(OUT / "grid_checks.csv", index=False)

    print("\n================ STEP 0 RESULTS ================")
    print(f"Cases read from the grid files: {len(feats)} ({time.time() - t0:.0f} s)"
          + (f"  - MISSING {len(missing)}" if missing else ""))
    print(f"Grid blocks per case: {feats['active_cells'].iloc[0]:,} active, {feats['oil_cells'].iloc[0]:,} holding oil")
    print(f"Checks passed for all {len(checks)} cases: same grid, porosity and permeability follow the 4 settings, "
          f"identical starting pressure and oil/water content")
    print(f"Oil-filled pore volume: {feats['oil_pore_volume'].min() / 1e6:.0f}-{feats['oil_pore_volume'].max() / 1e6:.0f} "
          f"million reservoir barrels across cases")
    print(f"Oil in place per unit porosity multiplier: {per_poro.mean() / 1e6:.1f} million (varies by "
          f"{per_poro.std() / per_poro.mean():.2%} between cases -> porosity alone sets the oil in place)")
    print("Saved outputs/grid_features.csv, outputs/grid_checks.csv")
    save_metrics(grid_cases_read=int(len(feats)), grid_cases_missing=missing, grid_checks_passed=True,
                 oil_pore_volume_per_poro=float(per_poro.mean()), oil_pore_volume_cv=float(per_poro.std() / per_poro.mean()),
                 grid_active_cells=int(feats["active_cells"].iloc[0]), grid_fingerprint=key)


if __name__ == "__main__":
    main()
