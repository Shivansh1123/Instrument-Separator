.PHONY: help install install-dev test lint type-check format clean demo train eval export-onnx

help: ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install the package and dependencies
	python -m pip install -r requirements.txt
	python -m pip install -e .

install-dev: ## Install development dependencies
	python -m pip install -r requirements.txt
	python -m pip install -e .
	python -m pip install -e ".[dev]"

test: ## Run tests with coverage
	pytest tests/ --cov=src --cov-report=html --cov-report=term-missing

test-fast: ## Run tests without coverage
	pytest tests/ -v

lint: ## Run linting
	flake8 src/ tests/
	black --check src/ tests/
	isort --check-only src/ tests/

format: ## Format code
	black src/ tests/
	isort src/ tests/

type-check: ## Run type checking
	mypy src/

clean: ## Clean up generated files
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .coverage
	rm -rf htmlcov/
	rm -rf runs/
	rm -rf logs/
	rm -rf wandb/
	rm -rf mlruns/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

demo: ## Start the Streamlit demo
	streamlit run demo/app_streamlit.py

train: ## Start training with default config
	python scripts/train.py --config configs/exp.yaml

eval: ## Run evaluation (requires checkpoint)
	@echo "Usage: make eval CHECKPOINT=runs/experiment/best.pt"
	python scripts/eval.py --checkpoint $(CHECKPOINT) --dataset test

export-onnx: ## Export model to ONNX format
	bash scripts/export_onnx.sh

setup-data: ## Download and setup MUSDB18 dataset
	@echo "Please download MUSDB18 dataset manually and place it in data/ directory"
	@echo "See: https://sigsep.github.io/datasets/musdb.html"

benchmark: ## Run benchmark comparison with baselines
	python scripts/benchmark.py --checkpoint runs/experiment/best.pt

ci: ## Run CI pipeline locally
	make lint
	make type-check
	make test
