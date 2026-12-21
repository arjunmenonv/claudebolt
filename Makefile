PYTHON ?= python3
PORT ?= 8089
WEB_PORT ?= 8090
ARTIFACTS ?= artifacts

.DEFAULT_GOAL := help

.PHONY: help install test test-all test-cuda check serve serve-web web clean

help: ## Show available targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Install package in editable mode with test extras
	$(PYTHON) -m pip install --no-build-isolation -e '.[test]'

test: ## Run hermetic unit tests (no GPU or compiler required)
	$(PYTHON) -m pytest -q -m "not integration"

test-all: ## Run all tests including toolchain integration tests
	$(PYTHON) -m pytest -q

test-cuda: ## Run full test suite inside the NVIDIA CUDA 13.5 container
	./cuda.sh pytest -q

check: test ## Run unit tests and validate docs/index.html (zero-CDN + JS syntax)
	@$(PYTHON) -c 'import pathlib, re; h = pathlib.Path("docs/index.html").read_text(); assert "cdn" not in h.lower(), "docs/index.html mentions cdn"; bad = [m.group(1) for m in re.finditer(r"(?:src|href)=\"([^\"]*)\"", h) if m.group(1).startswith(("http://", "https://", "//"))]; assert not bad, f"external URLs in docs/index.html: {bad}"; print("docs/index.html self-contained check: OK")'
	@if command -v node >/dev/null 2>&1; then \
		node -e 'const fs=require("fs"),vm=require("vm");const h=fs.readFileSync("docs/index.html","utf8");const ss=[...h.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]);ss.forEach((s,i)=>new vm.Script(s,{filename:`docs_script_$${i}.js`}));console.log(`docs/index.html JS syntax check: OK ($${ss.length} scripts)`);'; \
	else \
		echo "node not found; skipping JS syntax check"; \
	fi

serve: ## Serve artifacts/ with no-cache headers (override PORT/ARTIFACTS)
	$(PYTHON) -m claudebolt.serve $(PORT) --artifacts $(ARTIFACTS)

serve-web: ## Serve static GitHub Pages bundle in docs/ (override WEB_PORT)
	$(PYTHON) -m http.server $(WEB_PORT) --directory docs

web: ## Rebuild docs/ from curated NVIDIA artifact runs
	$(PYTHON) -m claudebolt.web build --out docs \
		--run $(ARTIFACTS)/cutile_gemm=cutile-gemm \
		--run $(ARTIFACTS)/cute_blackwell_gemm=cute-blackwell-gemm \
		--run $(ARTIFACTS)/triton_tileir_matmul=triton-tileir-matmul

clean: ## Remove build, packaging, and pytest cache artifacts
	rm -rf build dist *.egg-info .pytest_cache
	find . -type d -name __pycache__ -not -path './.git/*' -exec rm -rf {} +
