.RECIPEPREFIX = >
.PHONY: all check clean dino

# How Python is started. Inside the container this is uv; to try the pipeline on a machine without uv,
# run e.g.  make PY=python3
PY ?= uv run python

# Every raw input file. If any of them changes, everything is rebuilt.
RAW := $(shell find data/raw -type f)

# The scripts that turn the database into pictures and labels.
TENSOR_SRC := scripts/make_tensors.py scripts/crop_sensors.py scripts/samples.py scripts/split.py
# The scripts that train the model, score it, explain it, and draw the figures / report.
MODEL_SRC   := scripts/data_io.py scripts/model.py scripts/train.py
# Segmentation (colour rule and DINOv2).  Slow, so it runs only on `make dino` / `just dino`; its results
# are committed in results/dino/ and the rest of the pipeline reads them from there.
SEG_SRC     := scripts/seg_common.py scripts/seg_rule.py scripts/dino_pristine.py scripts/dino_teach_pristine.py \
               scripts/dino_exposed.py
DINO        := results/dino/all_sensors.json
SCORE_SRC   := scripts/metrics.py scripts/evaluate.py
ANALYZE_SRC := scripts/analyze.py scripts/conditions.py
EXPLORE_SRC := scripts/explore.py scripts/conditions.py scripts/data_io.py scripts/metrics.py scripts/plotstyle.py
FIG_SRC     := scripts/plotstyle.py scripts/make_figures.py
CHECK_SRC   := scripts/check.py scripts/check_results.py
# The scripts that build the database (everything that is not in one of the lists above).
DB_SRC := $(filter-out $(TENSOR_SRC) $(MODEL_SRC) $(SCORE_SRC) $(ANALYZE_SRC) $(EXPLORE_SRC) $(FIG_SRC) \
                       $(SEG_SRC) scripts/make_report.py $(CHECK_SRC),$(wildcard scripts/*.py))

INPUTS  := data/inputs/train.safetensors data/inputs/eval.safetensors
MODEL   := build/model/model.joblib build/model/history.json
EXPLORE := results/explore.json results/figures/pairplot.pdf results/figures/crops.pdf
FIGURES := results/figures/training_curve.pdf results/figures/roc.pdf results/figures/confusion.pdf \
           results/figures/parity.pdf results/figures/umap.pdf results/figures/attribution.pdf \
           results/figures/damage_vs_ttf.pdf

# The whole chain, in order:
#   raw files -> database -> tensors -> trained model -> results.json + analysis.json -> figures + numbers -> report.pdf
#   database -> (make dino, slow, committed) results/dino/ = measured damage per sensor ---^
#                                    \-> explore.json + exploration figures (training data only) ------------^
all: build/idc.duckdb $(INPUTS) results/report.pdf

# The database is rebuilt only if the scripts, the schema or any raw file changed.
# (The same step also rewrites results/idc_tests_*.csv/parquet, which conditions.py reads.)
build/idc.duckdb: $(DB_SRC) schema.sql $(RAW)
> $(PY) scripts/build_db.py

# One run writes both files (the "&:" means "these come from one recipe").
$(INPUTS) &: build/idc.duckdb $(TENSOR_SRC)
> $(PY) scripts/make_tensors.py

# Look at the TRAINING data: pair plot, example pictures, a few numbers.  Never opens the held-out file.
$(EXPLORE) &: data/inputs/train.safetensors build/idc.duckdb $(EXPLORE_SRC)
> $(PY) scripts/explore.py

# Training reads ONLY the training file. The held-out file is left out of this list on purpose, so
# the model cannot depend on it. New data -> new train.safetensors -> the model is retrained.
$(MODEL) &: data/inputs/train.safetensors $(MODEL_SRC)
> $(PY) scripts/train.py

# Measure damage on every exposed sensor with the colour rule and DINOv2 (about 4 hours on a laptop CPU),
# and check DINOv2 on the clean templates.  Not part of `all`: the results are committed in results/dino/.
dino: build/idc.duckdb
> $(PY) scripts/dino_teach_pristine.py
> $(PY) scripts/dino_exposed.py --all
> mkdir -p results/dino
> cp build/dino_teach_pristine/answer_key.png build/dino_teach_pristine/check_maps_all.png \
     build/dino_teach_pristine/scores.json build/dino_exposed/all_sensors.json build/dino_exposed/maps.png results/dino/

# Scoring is the first step that opens the held-out file. Writes every score the report uses:
# the picture baseline, the damage models (fitted here on the measured damage of the training boards), both controls.
results/results.json: $(MODEL) $(INPUTS) $(DINO) $(MODEL_SRC) $(SCORE_SRC)
> $(PY) scripts/evaluate.py

# What the trained model has learned: UMAP of its internal values and attribution maps.
results/analysis.json: $(MODEL) $(INPUTS) build/idc.duckdb $(MODEL_SRC) $(ANALYZE_SRC) scripts/evaluate.py
> $(PY) scripts/analyze.py

# Model figures are drawn from results.json and analysis.json alone.
$(FIGURES) &: results/results.json results/analysis.json $(DINO) $(FIG_SRC)
> $(PY) scripts/make_figures.py

# The report's numbers are also taken from the result files alone.
build/report/numbers.tex: results/results.json results/analysis.json results/explore.json results/dino/scores.json \
                          scripts/make_report.py
> $(PY) scripts/make_report.py

# pdflatex is run twice so that figure, table and reference numbers resolve. The log is kept, and shown if it fails.
results/report.pdf: report/report.tex build/report/numbers.tex $(FIGURES) $(EXPLORE) results/dino/maps.png \
                    results/dino/check_maps_all.png
> mkdir -p build/report
> pdflatex -interaction=nonstopmode -halt-on-error -output-directory build/report report/report.tex > build/report/pdflatex.log || { tail -n 40 build/report/pdflatex.log; exit 1; }
> pdflatex -interaction=nonstopmode -halt-on-error -output-directory build/report report/report.tex > build/report/pdflatex.log || { tail -n 40 build/report/pdflatex.log; exit 1; }
> cp build/report/report.pdf results/report.pdf
> @echo "wrote results/report.pdf"

# Check the files and the results, then prove a second build would do nothing (make -q = "is it up to date?").
check: all
> $(PY) scripts/check.py
> $(PY) scripts/check_results.py
> @$(MAKE) --question all && echo "idempotent: a second build has nothing to redo"

clean:
> rm -rf build data/inputs results/results.json results/analysis.json results/explore.json results/report.pdf results/figures
