# Competition data (not included)

The data for this project belongs to the DataWorks Challenge 2026 organisers, so it is not in this
repository. If you have the competition files, put them in this folder (any folder inside the project
works: files are found by name).

| File | Needed? |
|---|---|
| `01 Introduction.xlsx` | Required: the 100 simulation cases and their parameters |
| `02 Field Production.xlsx` | Required: the real field's production history |
| `09 Template Deliverable.xlsx` | Required: the template the forecast is written into |
| `03`–`06 Train Cases`, `07 Validation Cases`, `08 Test Cases` | Optional: the 3D grid workbooks (250–330 MB each). Without them, the pipeline uses the measurements saved in `outputs/grid_features.csv` and `outputs/grid_checks.csv`. If you add them, add all six. |

Then run `python run_all.py` from the project folder.
