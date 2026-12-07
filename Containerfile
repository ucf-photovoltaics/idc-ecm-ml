# Small Python image that already includes uv (the tool that installs packages).
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# make runs the build steps in the Makefile.
# The two texlive packages are the small part of TeX Live that turns report/report.tex into a PDF
# (pdflatex, the article class, graphicx, geometry, booktabs, amsmath).
RUN apt-get update \
 && apt-get install -y --no-install-recommends make texlive-latex-base texlive-latex-recommended \
 && rm -rf /var/lib/apt/lists/*

# Keep the packages inside the image (not in your folder), install them once now,
# and never go online when the pipeline runs.
# MPLCONFIGDIR / NUMBA_CACHE_DIR: where matplotlib keeps its font list and where UMAP's compiled code is
# kept; both are filled once here (the last RUN), so the pipeline does not redo that work on every run.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_FROZEN=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/opt/cache/matplotlib NUMBA_CACHE_DIR=/opt/cache/numba
WORKDIR /work
COPY pyproject.toml uv.lock ./
RUN uv sync --no-install-project
# Fails here, early and clearly, if uv.lock is missing a package (run `uv lock` after editing pyproject.toml).
RUN /opt/venv/bin/python -c "import matplotlib.pyplot, seaborn, sklearn, scipy, joblib, umap, safetensors, duckdb, cv2, torch; print('packages ok')"
