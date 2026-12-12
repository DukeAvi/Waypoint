# Waypoint. On Windows run these through Git Bash or use the python commands directly.
PY ?= $(shell [ -x .venv/Scripts/python.exe ] && echo .venv/Scripts/python.exe || echo .venv/bin/python)

.PHONY: setup data features train tune decode serve ui test lint format tables all clean

setup:            ## create the virtualenv and install pinned dependencies
	python -m venv .venv
	$(PY) -m pip install -r requirements-dev.txt
	$(PY) -m pip install -e .

data:             ## EDA, data checks, reference alignment, Folium maps
	$(PY) -m waypoint eda

features:         ## candidate study, labelled feature cache, ablation
	$(PY) -m waypoint candidates
	$(PY) -m waypoint features
	$(PY) -m waypoint ablation

train:            ## model comparison (13 models, grouped CV, student_test)
	$(PY) -m waypoint compare

tune:             ## Optuna TPE study, tuned vs untuned, final model artifact
	$(PY) -m waypoint tune

decode:           ## HMM/Viterbi tuning, classifier vs HMM comparison, maps
	$(PY) -m waypoint decode

serve:            ## API on 0.0.0.0:8000
	$(PY) -m waypoint.api

ui:               ## static UI on :5500
	cd ui && python -m http.server 5500

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

tables:           ## regenerate tables and paste them into README/docs
	$(PY) scripts/error_analysis.py
	$(PY) scripts/readme_map.py
	$(PY) scripts/make_tables.py
	$(PY) scripts/update_docs.py

all:              ## everything from raw data, clean state
	bash scripts/run_all.sh

clean:
	rm -rf results/cache
