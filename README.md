# IDC electrochemical-migration database

Builds a DuckDB database of interdigitated-comb (IDC)
sensor data: time to failure, current vs. time, capacitance/impedance/phase
curves (CV and CF), and before/after microscope images.

## Run

```
just          # builds everything in a container (needs podman)
make all      # same thing on the host (needs uv)
```

The result is `build/idc.duckdb`. It is rebuilt from scratch each time and is
rebuilt only if the scripts, `schema.sql`, or a raw file changed.

Pipeline: `just -> podman -> make -> uv run python scripts/build_db.py -> build/idc.duckdb`

| File | Purpose |
|---|---|
| `Justfile`, `Containerfile`, `Makefile` | run the build in a container |
| `pyproject.toml`, `uv.lock` | Python packages (DuckDB) |
| `schema.sql` | the database schema (copied below) |
| `scripts/build_db.py` | creates the database and loads everything |
| `scripts/parse_filename.py`, `scan_files.py` | read file names, list and fingerprint (sha256) files |
| `scripts/masterlist.py` | clean the masterlist (conditions and time to failure) |
| `scripts/curves.py`, `images.py` | read curve CSVs and image names |
| `results/` | files written by the build (see Results below) |

## Where the raw data lives

`data/raw/` (inputs only, never modified by the build):

- `cf/`, `cv/`: capacitance vs. frequency and vs. voltage, each split into `*_pristine` and `*_exposed`
- `current_time/`: current vs. time logged during each test
- `imgscans_pristine/`, `imgscans_exposed/`: whole-board microscope scans (one pristine template per board type; one or more exposed scans per board; the newest is used)
- `idc_submersion_masterlist_20250505.csv`: the test log (conditions, time to failure)

## What to know about the data

- **File names** carry board, sensor, date, kind and sweep, e.g. `03_01_0026_U1_20250117_CF_1.csv`.
  The masterlist is used only for test conditions and time to failure, because its file-name columns are unreliable.
- **Board ID** `03_01_0041`: the middle number (`01`) is the board type (1, 4, 7, 10). All board types share the same sensor layout. Each board has sensors U1 to U4.
- **Sweep / scan number**: `0` = pristine, `1` or more = exposed (several = additional sweeps). Same for image scan numbers (`000` = pristine).
- **Pristine images** are shared references: one whole-board template per board type.
- **`ttf_ms`** is the time LabVIEW stopped the run. This is the label for the ML task.
- **`final_current_ma`** is the current at that moment. Early runs were logged by hand (in amps, converted to mA); later runs come from the last reading of the LabVIEW current file. If the masterlist date for a file is wrong, the sensor's newest current file is used. A few tests have no current file, and the value is blank.
- **Units**: capacitance is in **pF**, although the file header (written by the LabVIEW program) says F. Impedance is in ohms and phase angle in degrees. The column is called `capacitance_raw` because it holds the numbers exactly as in the file.
- **`v_test_merged`** gives one row per test (tests that were started). When a sensor has several files of one kind, the newest-dated one is used. A sensor tested twice gets the same newest files for both runs. Each test shows its board's newest exposed scan and the pristine template for its board type, so the four sensors of a board share the same image paths.

## Results

Every build also writes three files into `results/`, made from the view `v_test_merged` (one row per started test, 417 rows):

- `idc_tests_full.parquet`: everything, including the full current-vs-time, CV and CF curves (each curve is one list per row). Open it with DuckDB, pandas or Polars.
- `idc_tests_full.csv`: the same table as the Parquet, as a CSV. Each curve is written as a list in one cell, e.g. `[0.0, 0.1, ...]`. Read it with DuckDB, pandas or Polars; see the known issue below before opening it in Excel.
- `idc_tests_summary.csv`: only the one-value columns (board and sensor, voltage, acid, concentration, pH, time to failure, final current) plus the **repo path of each source file**: the current-vs-time CSV, the CV and CF CSVs (exposed and pristine), and the two images. The curves themselves are not in this file; open the file at that path, or use the Parquet. Opens in Excel.


Example, in any DuckDB session: `SELECT board_sensor, ttf_ms FROM 'results/idc_tests_full.parquet' LIMIT 5;`

### Known issue: the curves do not fit in an Excel cell

Excel allows at most 32,767 characters in one cell. A long current-vs-time curve (one test has 6,599 points) is longer than that, so in `idc_tests_full.csv` the end of such a list spills onto the next rows when the file is opened in Excel. The file itself is correct, and DuckDB, pandas and Polars read it fine. The build prints how many tests are affected. `idc_tests_summary.csv` has no curves and opens cleanly in Excel.

## Schema

One row is: a board (`boards`), a sensor on a board (`sensors`), a masterlist
liquid (`electrolytes`), one test of one sensor (`tests`), one CSV file
(`measurement_files`), one CSV's numbers with each column as a list
(`current_curves`, `cv_curves`, `cf_curves`), one whole-board scan (`images`).
Views: `v_test_merged` (one row per test, everything side by side) and
`v_ttf_check` (compares the last logged time with the masterlist time to failure).

```sql
-- boards: one row per physical board.
CREATE TABLE boards (
  board_id    VARCHAR PRIMARY KEY,     -- e.g. '03_01_0041'
  board_type  INTEGER NOT NULL         -- middle number of the ID: 1, 4, 7, 10
);

-- sensors: each board has four sensors, U1 to U4.
CREATE TABLE sensors (
  board_id      VARCHAR NOT NULL REFERENCES boards (board_id),
  sensor        VARCHAR NOT NULL CHECK (sensor IN ('U1','U2','U3','U4')),
  PRIMARY KEY (board_id, sensor)
);

-- electrolytes: the liquid the sensor sat in.
CREATE TABLE electrolytes (
  electrolyte_id    INTEGER PRIMARY KEY,
  raw_label         VARCHAR NOT NULL UNIQUE,  -- exactly as written in the masterlist
  acid              VARCHAR,                  -- 'Adipic' or 'Succinic'; blank for pure DI water
  concentration_mm  DOUBLE                    -- millimolar (mM); blank for pure DI water
);

-- tests: one row per test of one sensor (one masterlist row).
CREATE TABLE tests (
  test_id         INTEGER PRIMARY KEY,
  board_id        VARCHAR NOT NULL,
  sensor          VARCHAR NOT NULL,
  run_number      INTEGER NOT NULL DEFAULT 1,  -- 1 = first test of this sensor
  status          VARCHAR NOT NULL CHECK (status IN
                    ('Not started','In progress','Measure/Scanned','Failed')),
  ttf_ms          INTEGER,                     -- ms; when LabVIEW stopped the run (the ML label)
  final_current_ma DOUBLE,                     -- mA; current at stop (hand-logged amps x1000, or last reading of the current file)
  location        VARCHAR,                     -- lab/room, e.g. 'CREOL-A112'
  test_date       DATE,                        -- from the masterlist's M/D/YYYY
  electrolyte_id  INTEGER REFERENCES electrolytes (electrolyte_id),
  voltage_v       DOUBLE,                      -- applied bias, volts
  ph              DOUBLE,                      -- pH, when recorded
  notes           VARCHAR,                     -- free text, as written
  source_row      INTEGER NOT NULL,            -- row number in the masterlist
  FOREIGN KEY (board_id, sensor) REFERENCES sensors (board_id, sensor),
  UNIQUE (board_id, sensor, run_number),
  CHECK (status <> 'Not started' OR ttf_ms IS NULL)
);

-- measurement_files: one row per CSV found in the folders, read from the filename.
CREATE TABLE measurement_files (
  file_id       INTEGER PRIMARY KEY,
  board_id      VARCHAR NOT NULL,
  sensor        VARCHAR NOT NULL,
  kind          VARCHAR NOT NULL CHECK (kind IN ('CV','CF','CURRENT_TIME')),
  file_date     DATE NOT NULL,                -- date in the filename
  sweep_index   INTEGER CHECK (sweep_index >= 0),  -- 0 = pristine, 1+ = exposed; blank for current files
  repo_path     VARCHAR NOT NULL UNIQUE,      -- where the file lives in the repo
  sha256        VARCHAR NOT NULL,             -- fingerprint of the raw file
  FOREIGN KEY (board_id, sensor) REFERENCES sensors (board_id, sensor),
  UNIQUE (board_id, sensor, kind, file_date, sweep_index)
);

-- current_curves: current vs time for one test file. One row per file, one list per CSV column.
CREATE TABLE current_curves (
  file_id     INTEGER PRIMARY KEY REFERENCES measurement_files (file_id),
  time_ms     DOUBLE[] NOT NULL,              -- ms since the file started
  current_ma  FLOAT[]  NOT NULL,              -- mA
  CHECK (len(time_ms) = len(current_ma))
);

-- cv_curves: capacitance, impedance, phase vs voltage for one file.
CREATE TABLE cv_curves (
  file_id          INTEGER PRIMARY KEY REFERENCES measurement_files (file_id),
  voltage_v        DOUBLE[] NOT NULL,         -- volts
  capacitance_raw  FLOAT[]  NOT NULL,         -- pF (the file header says F, but the values are pF)
  impedance_ohm    FLOAT[]  NOT NULL,         -- ohms
  phase_deg        FLOAT[]  NOT NULL,         -- degrees
  CHECK (len(voltage_v) = len(capacitance_raw)
         AND len(voltage_v) = len(impedance_ohm)
         AND len(voltage_v) = len(phase_deg))
);

-- cf_curves: capacitance, impedance, phase vs frequency for one file.
CREATE TABLE cf_curves (
  file_id          INTEGER PRIMARY KEY REFERENCES measurement_files (file_id),
  frequency_hz     DOUBLE[] NOT NULL,         -- hertz
  capacitance_raw  FLOAT[]  NOT NULL,         -- pF (the file header says F, but the values are pF)
  impedance_ohm    FLOAT[]  NOT NULL,         -- ohms
  phase_deg        FLOAT[]  NOT NULL,         -- degrees
  CHECK (len(frequency_hz) = len(capacitance_raw)
         AND len(frequency_hz) = len(impedance_ohm)
         AND len(frequency_hz) = len(phase_deg))
);

-- images: whole-board microscope scans (the pictures stay as files).
CREATE TABLE images (
  image_id    INTEGER PRIMARY KEY,
  board_id    VARCHAR NOT NULL REFERENCES boards (board_id),
  board_type  INTEGER NOT NULL,             -- copied from the board ID
  scan_date   DATE,                         -- date in the filename; blank for pristine templates
  scan_index  INTEGER NOT NULL CHECK (scan_index >= 0),  -- 0 = pristine template (shared per board type), 1+ = exposed
  repo_path   VARCHAR NOT NULL UNIQUE,
  sha256      VARCHAR NOT NULL,
  UNIQUE (board_id, scan_date, scan_index)
);
```

The full file, including the views, is `schema.sql`.

## ETL part 2: pictures and labels for a model

Pipeline: `Justfile -> Containerfile -> Makefile -> scripts/*.py -> build/idc.duckdb -> data/inputs/{train,eval}.safetensors`

### What one sample is

One sensor (U1-U4) on one board with a measured time to failure (test status `Failed` or
`Measure/Scanned`; `In progress` and `Not started` are left out). That gives 367 samples from 92 boards.
Each sample is a two-layer grey-scale picture, layer 0 = pristine sensor, layer 1 = exposed sensor,
and a label: time to failure in ms.

| Step | Script | What it does |
|---|---|---|
| list samples | `scripts/samples.py` | queries the database; newest exposed scan per board (latest date, then highest scan number); pristine template for the board type |
| cut out sensors | `scripts/crop_sensors.py` | levels the board scan (tilt, centre, size), cuts each sensor with a margin so electrode ends are not clipped |
| split | `scripts/split.py` | by BOARD, seeded, same every run (below) |
| write files | `scripts/make_tensors.py` | fixed size per sensor, pristine enlarged to match, writes both files |
| check | `scripts/check.py` | shapes, blank pictures, labels, leakage, folds, DataLoader |

### No leakage

All sensors of a board go to the same side. 18 boards (71 samples) are held out for evaluation; the other
74 boards (296 samples) are dealt into 5 cross-validation folds. Boards are shuffled with a fixed seed
(5937) separately for each board type, so every type appears in every fold. `just check` stops if a
board is in both files or a fold is empty.

### Loading

~~~
from safetensors.torch import load_file
from torch.utils.data import DataLoader, TensorDataset

t = load_file("data/inputs/train.safetensors")
keep = t["U1_fold"] != 0                      # hold out cross-validation fold 0
data = TensorDataset(t["U1_x"][keep], t["U1_y"][keep])
loader = DataLoader(data, batch_size=4)
~~~

For each sensor S: `S_x` (uint8, N x 2 x H x W), `S_y` (ms), `S_fold` (0-4, or -1 for evaluation),
`S_board`, `S_run`. The file notes list the board IDs. Each sensor has its own fixed size
(U1 2496x1136, U2 1408x1840, U3 1232x2768, U4 1248x3696 at full resolution). `IDC_SCALE=0.125 just`
makes a small test version (delete `data/inputs` before a full build).

### Repeatable

`make` rebuilds only what changed: edit a picture script and only the two files are rebuilt; edit a
raw file and the database and files are rebuilt; edit nothing and nothing runs (`just check` prints this).
Output is written to a temporary name and swapped in, so a stopped build never leaves a half file.
Rebuilds should give identical files: compare `sha256sum data/inputs/*` before and after
`rm -rf build data/inputs && just`.

### Curves and LCR in the files

Every sample also carries its full, uncut measurements, per sensor `S`, NaN-padded to the longest curve:

| Name | Shape | Columns |
|---|---|---|
| `S_current` | [N, 2, 6599] | time (ms), current (mA) |
| `S_cv_exposed`, `S_cv_pristine` | [N, 4, 51] | voltage (V), capacitance (pF), impedance (ohm), phase (deg) |
| `S_cf_exposed`, `S_cf_pristine` | [N, 4, 61] | frequency (Hz), capacitance (pF), impedance (ohm), phase (deg) |
| `S_curve_len` | [N, 5] | real points in each of the five sets above (that order); 0 = no file, row is all NaN |

Use `curve_len` to mask the NaN padding. The file notes (`curves`) repeat this list.

**Warning (label leak):** the last time stamp of a current curve equals the time to failure (299 of 305 tests
within 5%). Do not feed a whole current curve to a model that predicts time to failure. These arrays are there
to correlate with image-derived measurements.

### Not done yet

Pictures are grey-scale (colour is dropped), and the alignment of pristine and exposed layers is checked by eye,
not by a number.

## Model & Report, part 1: train, score, report

Pipeline: `Justfile -> Containerfile -> Makefile -> scripts/*.py -> build/idc.duckdb -> data/inputs/*.safetensors -> build/model/ -> results/results.json -> results/figures/*.pdf + build/report/numbers.tex -> results/report.pdf`

`just` now runs the whole chain. In the terminal you see the model train (one line per epoch with the
training and check-set loss, then a small text picture of the curve), then the held-out scores of the
model, the dummy and the positive control. The finished report is `results/report.pdf`; its figures are
in `results/figures/`. `just check` also verifies the results (see "Checks" below).

The task: from the pristine and exposed pictures of one sensor (plus which sensor it is), guess
log10(time to failure in ms). The model is a deliberately simple baseline; making it good is part 2.

| Step | Script | What it does |
|---|---|---|
| read the tensors | `scripts/data_io.py` | stacks the four sensors into one list, shrinks pictures to 32x32 |
| model | `scripts/model.py` | the picture baseline: scikit-learn `TransformedTargetRegressor(make_pipeline(StandardScaler(), MLPRegressor(...)))` on 32x32 pictures |
| train | `scripts/train.py` | reads **only** `train.safetensors`; scikit-learn's early stopping (20% check set); writes `build/model/model.joblib` |
| score | `scripts/evaluate.py` | the only step that opens `eval.safetensors`; scores model, dummy and positive control; writes `results/results.json` |
| scoring helpers | `scripts/metrics.py` | scikit-learn / SciPy scores and board-level 95% intervals |
| figures | `scripts/make_figures.py`, `scripts/plotstyle.py` | training curve, ROC, confusion matrices, guessed-vs-true, UMAP, attribution maps; drawn with matplotlib from `results.json` and `analysis.json` only (see part 2) |
| report | `report/report.tex`, `scripts/make_report.py` | the text is static; every number comes from `build/report/numbers.tex`, written from `results.json` |
| check | `scripts/check_results.py` | see "Checks" |

### Three data roles, no leakage

| Role | Where it comes from | Used for |
|---|---|---|
| learn from | training file, folds 1-4 | fitting the weights |
| check set | training file, fold 0 (whole boards) | watching training and choosing the best epoch |
| held-out test | `eval.safetensors` (18 boards the model never sees) | the reported score, once, at the end |

### The two controls

- **Negative control (dummy):** ignores the pictures and always guesses the training average. It must
  score AUC 0.5 and R2 at or below 0. Any model has to beat it.
- **Positive control:** cheats on purpose. The last time stamp of the current-vs-time curve *is* the
  time to failure (the label leak noted above), so a straight line through it, fitted on the training
  samples, must score very well. It shows that loading, ordering and scoring work. Only the sensors that
  have a current file can use it (46 of the 71 held-out ones with the current data); the rest get the training
  average, so the report also scores everything on just the sensors that have a current file.

Scores are R2, MAE (in log10 ms, also shown as a "typical miss" factor), Spearman, and AUC for telling
short-lived sensors (below the training median) from long-lived ones. The 95% intervals re-draw whole
boards 1000 times, because sensors on a board are not independent.

### Checks

`just check` (after the ETL checks) stops with `STOP: ...` if: results are missing or not finite; a board
is in both files; the dummy does not score AUC 0.5 and R2 <= 0; the positive control does not reproduce the
truth on sensors with a current file (R2 >= 0.9); the training loss did not go down; a figure or the report is
missing; or the numbers in the report differ from `results.json`. It does not ask the model to be good.

### What happens when the data change

`make` follows the arrows above, so a change anywhere re-runs only what depends on it:

| You change | What re-runs |
|---|---|
| a raw file, `schema.sql`, a database script | everything (database, tensors, model, scores, figures, report) |
| a tensor script (`crop_sensors.py`, `split.py`, ...) | tensors, model, scores, figures, report |
| `train.safetensors` | model, scores, figures, report |
| `eval.safetensors` only | scores, figures, report (**not** training) |
| `model.py`, `train.py`, `data_io.py` | model, scores, figures, report |
| `evaluate.py`, `metrics.py` | scores, figures, report |
| `analyze.py`, `conditions.py` | UMAP and attribution maps, figures, report |
| `explore.py` | pair plot, example pictures, report |
| `make_figures.py`, `plotstyle.py` | figures, report |
| `report/report.tex`, `make_report.py` | report only |

`make clean` removes `build/`, `data/inputs/` and the generated results (including `analysis.json` and `explore.json`); the committed `results/idc_tests_*`
files stay. On a machine without `uv`, `make PY=python3` runs the same chain with your own Python.

### Feedback on part 1, and what changed

- **Standard tools instead of hand-written ones.** The numpy network and hand-written Adam, the plotting
  helper and most of the scoring code were replaced by scikit-learn, SciPy, matplotlib and seaborn.
- **32x32 throws the dendrites away.** The pictures are now segmented at full resolution (next section) and
  the model works on the measured damaged areas. The 32x32 network is kept only as the baseline.

## Model & Report, part 2: the final report

Pipeline: `Justfile -> Containerfile -> Makefile -> scripts/*.py -> build/idc.duckdb -> data/inputs/*.safetensors -> build/model/ -> results/{results,analysis,explore}.json -> results/figures/*.pdf + build/report/numbers.tex -> results/report.pdf`

`results/report.pdf` is now laid out as a scientific article (abstract, introduction, methods, results,
discussion, conclusion, references).  Boxes titled **To write** in the PDF are the parts still to be
written in `report/report.tex` (`\towrite{...}`); `just check` lists the lines of any that are left.
`just check` also stops if the UMAP or attribution results are incomplete, if the exploration used anything but
the training boards, or if the dummy's balanced accuracy is not exactly 0.5.

| Step | Script | What it does |
|---|---|---|
| look at the data | `scripts/explore.py` | **training boards only**: pair plot of log10 time to failure, voltage, acid, and two rule-based picture numbers (changed pixels, darkening); example pictures; rank correlations -> `results/explore.json` |
| what the model learned | `scripts/analyze.py` | UMAP of what the model computes before its answer (all samples), and occlusion attribution maps for 4 held-out sensors -> `results/analysis.json` |
| test conditions | `scripts/conditions.py` | voltage, liquid and acid concentration of each sample, from `results/idc_tests_summary.csv` (figures, and inputs of the conditions models) |
| one look | `scripts/plotstyle.py` | colours, fonts and sizes shared by every figure |

Figures in `results/figures/`: `crops`, `pairplot` (exploration); `training_curve`, `roc`, `confusion`,
`parity` (performance, held-out set next to the dummy and positive control); `umap`, `attribution`
(interpretation).  The confusion matrices and balanced accuracy use the training median as the cut-off
between short- and long-lived, the same split as the AUC.

**Attribution maps (instead of pixel SHAP).**  Each small square of the exposed picture is swapped for
the same square of the pristine picture ("undo the damage here") and the change in the guess is mapped.
It only needs `predict`, so it works for any model, and it is far cheaper than SHAP on thousands of pixels.

**After editing `pyproject.toml`, run `uv lock`** and commit `uv.lock`: the container installs exactly what
`uv.lock` lists (`UV_FROZEN=1`), and its last build step stops with an import error if a package is missing.
Part 2 adds matplotlib, seaborn, pandas, umap-learn, scikit-learn and SciPy.

## Final model: segmentation, then damaged area, then time to failure

Pipeline: `database -> (just dino, slow) -> results/dino/ (committed) -> evaluate.py -> results.json -> figures + report`

| Step | Script | What it does |
|---|---|---|
| shared settings | `scripts/seg_common.py` | class names and colours (substrate yellow, clean finger black, deposit magenta, corroded cyan), picture sizes |
| colour rule | `scripts/seg_rule.py` | CIELAB colour compared with the clean template, after fitting the finger stripes |
| DINOv2 on clean boards | `scripts/dino_pristine.py`, `scripts/dino_teach_pristine.py` | pretrained DINOv2 (not fine-tuned) describes 70 um squares; a logistic regression taught on the 16 clean templates finds fingers vs substrate; each template is checked by a classifier taught on the others |
| DINOv2 on exposed boards | `scripts/dino_exposed.py --all` | flags squares that look unlike any clean square; damage = share of gaps with deposit and of fingers corroded, for colour, DINOv2, both and either -> `all_sensors.json` |
| damage -> time to failure | `scripts/evaluate.py` | fits, on the training boards, small models on the measured damage, the test conditions (voltage, liquid, acid concentration) or both (scikit-learn MLP or ridge); compares them by 5-fold cross-validation on the training boards; scores all of them on the held-out boards |

`just dino` re-runs the segmentation (about 4 hours on a laptop CPU, downloads DINOv2 once into
`build/torch`) and copies its outputs to `results/dino/`, which is committed; plain `just` reuses them.
Nothing is trained on the exposed pictures: segmentation is a measurement, and only the small regression
from damage to time to failure is fitted.

**What predicts lifetime.** The test conditions alone (known before the test) already forecast the time to
failure well; the measured damage adds a little on top. Capacitance-frequency and capacitance-voltage
summaries, gradient boosting and random forests were tried and did not improve the cross-validated score.

**Caveat.** The exposed scan is taken after the test, so more damage goes with a longer life (the sensor sat
in the liquid longer). The damage records how long a sensor survived; forecasting needs pictures of the same
sensor during the test.
