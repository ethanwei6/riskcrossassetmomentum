PYTHON ?= python
PYTHONPATH := src

.PHONY: test demo demo-fast serve-dashboard clean

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests

demo-fast:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m risk_momentum.cli run-demo --output-dir reports/generated/demo-fast --skip-robustness

demo:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m risk_momentum.cli run-demo --output-dir reports/generated/demo

serve-dashboard:
	$(PYTHON) -m http.server 8000

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find reports/generated -mindepth 1 ! -name ".gitkeep" -exec rm -rf {} +
	find dashboard/data -mindepth 1 ! -name ".gitkeep" ! -name "dashboard_data.json" -exec rm -rf {} +
