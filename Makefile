# VehicleGPT — Single-Repo Build, Inference & Verification Makefile
# All offline workflows run on Python >= 3.10 stdlib with zero cloud calls.

PYTHON ?= python3
DB ?= demo/data/vehicle_demo.sqlite
PORT ?= 8770
LLAMA_URL ?=
QUESTION ?= Why has my driving range reduced over the last two weeks?

.PHONY: help verify test test-demo test-root test-showcase infer infer-brief5 infer-cpi infer-eavr demo showcase walkthrough deck lint

help: ## Show available VehicleGPT targets
	@echo "VehicleGPT — Grounded, Checkable, Fully Offline Automotive AI"
	@echo ""
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-16s %s\n", $$1, $$2}'

verify: ## Run freeze check, baseline conflict audit, GSN evidence check (if present), and full test suite
	$(PYTHON) -m bench.freeze_eval_spec --verify docs/r2/EVAL_FREEZE_MANIFEST.json
	$(PYTHON) scripts/check_baseline_conflicts.py
	@if [ -f scripts/verify_gsn_evidence.py ]; then \
		$(PYTHON) scripts/verify_gsn_evidence.py; \
	fi
	$(MAKE) test

test: test-demo test-root ## Run all Python unit tests (demo/tests + tests)

test-demo: ## Run demo/tests unit test suite
	$(PYTHON) -m unittest discover -s demo/tests -p 'test_*.py'

test-root: ## Run root tests/ unit test suite
	$(PYTHON) -m unittest discover -s tests -p 'test_*.py'

test-showcase: ## Type-check, test, and build the React/Three.js showcase UI (requires showcase/node_modules)
	@if [ ! -d showcase/node_modules ]; then \
		echo "showcase/node_modules not installed. Run: cd showcase && npm install"; \
		exit 1; \
	fi
	cd showcase && npx tsc --noEmit && npm test && npm run build

infer: ## Run single offline query via unified CLI (override QUESTION="..." or LLAMA_URL=http://127.0.0.1:8081)
	$(PYTHON) -m demo.infer --db "$(DB)" --question "$(QUESTION)" $(if $(LLAMA_URL),--llama-url "$(LLAMA_URL)",)

infer-brief5: ## Run all 5 official TELIPORT Case Study 5 prompt examples offline
	$(PYTHON) -m demo.infer --db "$(DB)" --suite brief5 $(if $(LLAMA_URL),--llama-url "$(LLAMA_URL)",)

infer-cpi: ## Run live Cyber-vs-Physical CAN spoof vs real cooling fault contrast + incident replay
	$(PYTHON) -m demo.infer --db "$(DB)" --cpi-demo

infer-eavr: ## Run EAVR active multi-hypothesis diagnosis + iterative EIG Reveal-signal beat
	$(PYTHON) -m demo.infer --db "$(DB)" --eavr-demo

demo: ## Bootstrap local SQLite store (if absent) and start VehicleGPT web cockpit on 127.0.0.1:8770
	@if [ ! -f "$(DB)" ]; then $(PYTHON) -m demo.store --out "$(DB)"; fi
	$(PYTHON) -m demo.server --db "$(DB)" --port "$(PORT)" --eavr --qsig --cel --no-voice $(if $(LLAMA_URL),--llm "$(LLAMA_URL)",--no-llm)

showcase: ## Start the offline 3D cockpit showcase dev server (showcase/)
	cd showcase && npm run dev

walkthrough: ## Build and check the offline single-file 3D walkthrough (walkthrough/)
	cd walkthrough && node build.mjs --check

deck: ## Regenerate Round 2 submission slide deck (if python-pptx/matplotlib installed)
	@if [ -f docs/teliport/round2/submission/build_r2_deck.py ]; then \
		$(PYTHON) docs/teliport/round2/submission/build_r2_deck.py; \
	else \
		$(PYTHON) docs/r2/build_deck.py; \
	fi

lint: ## Run strict ruff + basedpyright lint gate on unified inference CLI and tests
	bash scripts/lint_strict.sh demo/infer.py
	uv run -q --no-project --with ruff ruff check --config pyproject.toml tests/test_infer_cli.py
	uv run -q --no-project --with ruff ruff format --config pyproject.toml --check tests/test_infer_cli.py
