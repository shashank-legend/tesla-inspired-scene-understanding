.PHONY: run test bench
PY ?= backend/.venv/bin/python

run:      ## start the dashboard on http://localhost:8000
	./start.sh

test:     ## unit tests (no GPU / video needed)
	cd backend && $(PY) -m pytest -q

bench:    ## offline accuracy benchmark against synthetic ground truth
	cd backend && $(PY) evaluate.py --json ../docs/benchmark.json
