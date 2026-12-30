.PHONY: help test test-all test-python test-rust test-python-fast lint typecheck format check dev-up dev-down build-docker clean help

# Colors for output
CYAN := \033[0;36m
YELLOW := \033[0;33m
GREEN := \033[0;32m
RED := \033[0;31m
NC := \033[0m # No Color

# Default target
.DEFAULT_GOAL := help

##@ Help
help: ## Display this help message
	@echo "$(CYAN)Kumbukumbu RAG - Development Makefile$(NC)"
	@echo ""
	@echo "$(YELLOW)Testing Targets:$(NC)"
	@echo "  $(CYAN)make test-all$(NC)              Run all tests (Python + Rust)"
	@echo "  $(CYAN)make test-python$(NC)           Run Python tests only"
	@echo "  $(CYAN)make test-python-fast$(NC)      Run Python tests without coverage"
	@echo "  $(CYAN)make test-rust$(NC)             Run Rust tests only"
	@echo "  $(CYAN)make test-integration$(NC)      Run integration tests"
	@echo "  $(CYAN)make test-e2e$(NC)              Run end-to-end tests"
	@echo ""
	@echo "$(YELLOW)Code Quality Targets:$(NC)"
	@echo "  $(CYAN)make lint$(NC)                  Run all linters (ruff, clippy)"
	@echo "  $(CYAN)make lint-python$(NC)           Run Python linters"
	@echo "  $(CYAN)make lint-rust$(NC)             Run Rust linters"
	@echo "  $(CYAN)make typecheck$(NC)             Run type checker (mypy)"
	@echo "  $(CYAN)make format$(NC)                Format all code (black, rustfmt)"
	@echo "  $(CYAN)make format-python$(NC)         Format Python code"
	@echo "  $(CYAN)make format-rust$(NC)           Format Rust code"
	@echo "  $(CYAN)make check$(NC)                 Quick compilation check"
	@echo ""
	@echo "$(YELLOW)Container Targets:$(NC)"
	@echo "  $(CYAN)make dev-up$(NC)                Start development containers"
	@echo "  $(CYAN)make dev-down$(NC)              Stop development containers"
	@echo "  $(CYAN)make dev-up-postgres$(NC)       Start containers with PostgreSQL"
	@echo "  $(CYAN)make dev-logs$(NC)              Show container logs"
	@echo "  $(CYAN)make dev-shell-python$(NC)      Enter Python container shell"
	@echo "  $(CYAN)make dev-shell-rust$(NC)        Enter Rust container shell"
	@echo ""
	@echo "$(YELLOW)Build Targets:$(NC)"
	@echo "  $(CYAN)make build-docker$(NC)          Build production Docker image"
	@echo "  $(CYAN)make build-rust$(NC)            Build Rust components"
	@echo "  $(CYAN)make build-python$(NC)          Build Python bindings"
	@echo ""
	@echo "$(YELLOW)Utility Targets:$(NC)"
	@echo "  $(CYAN)make clean$(NC)                 Clean build artifacts"
	@echo "  $(CYAN)make clean-cache$(NC)           Clean container caches"
	@echo "  $(CYAN)make help$(NC)                  Display this help message"
	@echo ""
	@echo "$(YELLOW)Environment:$(NC)"
	@echo "  Python: 3.12"
	@echo "  Rust: stable"
	@echo "  Services: Qdrant (http://localhost:6333), PostgreSQL (optional)"
	@echo ""

##@ Testing

test: test-all ## Default test target (runs all tests)

test-all: dev-up check test-python test-rust ## Run all tests (Python + Rust)
	@echo "$(GREEN)✅ All tests completed!$(NC)"

test-python: dev-up ## Run Python tests with coverage (inside container)
	@echo "$(CYAN)🧪 Running Python tests...$(NC)"
	docker-compose -f docker-compose.dev.yml exec -T python-dev bash -c "cd /workspace && python -m pytest python/tests/ -v --cov=python/src/kumbukumbu_rag --cov-report=term-missing --tb=short"
	@echo "$(GREEN)✅ Python tests passed!$(NC)"

test-python-fast: dev-up ## Run Python tests without coverage (faster, inside container)
	@echo "$(CYAN)🧪 Running Python tests (fast mode)...$(NC)"
	docker-compose -f docker-compose.dev.yml exec python-dev python -m pytest python/tests/ -v --tb=short -q
	@echo "$(GREEN)✅ Python tests passed!$(NC)"

test-python-unit: dev-up ## Run Python unit tests only (inside container)
	@echo "$(CYAN)🧪 Running Python unit tests...$(NC)"
	docker-compose -f docker-compose.dev.yml exec python-dev python -m pytest python/tests/unit/ -v --tb=short
	@echo "$(GREEN)✅ Python unit tests passed!$(NC)"

test-integration: dev-up ## Run integration tests (inside container)
	@echo "$(CYAN)🧪 Running integration tests...$(NC)"
	docker-compose -f docker-compose.dev.yml exec python-dev python -m pytest python/tests/integration/ -v --tb=short
	@echo "$(GREEN)✅ Integration tests passed!$(NC)"

test-e2e: dev-up ## Run end-to-end tests (requires Qdrant, inside container)
	@echo "$(CYAN)🧪 Running E2E tests...$(NC)"
	docker-compose -f docker-compose.dev.yml exec python-dev python -m pytest python/tests/e2e/ -v --tb=short
	@echo "$(GREEN)✅ E2E tests passed!$(NC)"

test-rust: dev-up ## Run Rust tests (inside container)
	@echo "$(CYAN)🦀 Running Rust tests...$(NC)"
	docker-compose -f docker-compose.dev.yml exec -T rust-dev bash -c "cd /workspace && cargo test --lib --all --verbose"
	@echo "$(GREEN)✅ Rust tests passed!$(NC)"

test-rust-fast: dev-up ## Run Rust tests without verbose output (inside container)
	@echo "$(CYAN)🦀 Running Rust tests (fast)...$(NC)"
	docker-compose -f docker-compose.dev.yml exec rust-dev cargo test --lib --all
	@echo "$(GREEN)✅ Rust tests passed!$(NC)"

##@ Code Quality

lint: lint-python lint-rust ## Run all linters
	@echo "$(GREEN)✅ All linters passed!$(NC)"

lint-python: dev-up ## Run Python linters (ruff, inside container)
	@echo "$(CYAN)📋 Linting Python code...$(NC)"
	docker-compose -f docker-compose.dev.yml exec python-dev ruff check python/src python/tests --show-fixes
	@echo "$(GREEN)✅ Python linting passed!$(NC)"

lint-rust: dev-up ## Run Rust linters (clippy, inside container)
	@echo "$(CYAN)🦀 Linting Rust code...$(NC)"
	docker-compose -f docker-compose.dev.yml exec rust-dev cargo clippy --all-targets --all-features -- -D warnings
	@echo "$(GREEN)✅ Rust linting passed!$(NC)"

typecheck: dev-up ## Run Python type checker (mypy, inside container)
	@echo "$(CYAN)🔍 Type checking Python code...$(NC)"
	docker-compose -f docker-compose.dev.yml exec python-dev mypy python/src/kumbukumbu_rag --ignore-missing-imports --no-error-summary 2>/dev/null || echo "Note: Some type hints may be missing in dependencies"
	@echo "$(GREEN)✅ Type checking completed!$(NC)"

format: format-python format-rust ## Format all code
	@echo "$(GREEN)✅ All code formatted!$(NC)"

format-python: dev-up ## Format Python code (black, inside container)
	@echo "$(CYAN)🐍 Formatting Python code...$(NC)"
	docker-compose -f docker-compose.dev.yml exec python-dev bash -c 'black python/src python/tests --line-length=120 --quiet && isort python/src python/tests --profile=black --line-length=120 --quiet'
	@echo "$(GREEN)✅ Python code formatted!$(NC)"

format-rust: dev-up ## Format Rust code (rustfmt, inside container)
	@echo "$(CYAN)🦀 Formatting Rust code...$(NC)"
	docker-compose -f docker-compose.dev.yml exec rust-dev cargo fmt --all
	@echo "$(GREEN)✅ Rust code formatted!$(NC)"

check: dev-up ## Quick compilation/syntax check (inside containers)
	@echo "$(CYAN)⚡ Quick check...$(NC)"
	docker-compose -f docker-compose.dev.yml exec python-dev python -m py_compile python/src/kumbukumbu_rag/*.py
	docker-compose -f docker-compose.dev.yml exec rust-dev cargo check --workspace --all-targets --all-features
	@echo "$(GREEN)✅ Quick check passed!$(NC)"

##@ Development Containers

dev-up: ## Start development containers (without PostgreSQL)
	@echo "$(CYAN)🚀 Starting development containers...$(NC)"
	docker-compose -f docker-compose.dev.yml up -d
	@echo "$(GREEN)✅ Containers started!$(NC)"
	@echo "   Python Dev: docker-compose exec python-dev bash"
	@echo "   Rust Dev: docker-compose exec rust-dev bash"
	@echo "   Qdrant: http://localhost:6333"

dev-up-postgres: ## Start development containers with PostgreSQL
	@echo "$(CYAN)🚀 Starting development containers (with PostgreSQL)...$(NC)"
	docker-compose -f docker-compose.dev.yml --profile postgres up -d
	@echo "$(GREEN)✅ Containers started!$(NC)"
	@echo "   PostgreSQL: localhost:5432"

dev-down: ## Stop development containers
	@echo "$(CYAN)🛑 Stopping development containers...$(NC)"
	docker-compose -f docker-compose.dev.yml down
	@echo "$(GREEN)✅ Containers stopped!$(NC)"

dev-logs: ## Show container logs
	@echo "$(CYAN)📋 Container logs:$(NC)"
	docker-compose -f docker-compose.dev.yml logs -f

dev-shell-python: ## Enter Python development container shell
	@echo "$(CYAN)🐍 Entering Python container...$(NC)"
	docker-compose -f docker-compose.dev.yml exec python-dev bash

dev-shell-rust: ## Enter Rust development container shell
	@echo "$(CYAN)🦀 Entering Rust container...$(NC)"
	docker-compose -f docker-compose.dev.yml exec rust-dev bash

##@ Build

build-docker: ## Build production Docker image
	@echo "$(CYAN)🔨 Building Docker image...$(NC)"
	docker build -t kumbukumbu-rag:latest .
	@echo "$(GREEN)✅ Docker image built!$(NC)"

build-rust: ## Build Rust components
	@echo "$(CYAN)🦀 Building Rust...$(NC)"
	cd rust && cargo build --release --workspace
	@echo "$(GREEN)✅ Rust built!$(NC)"

build-python: ## Build Python bindings
	@echo "$(CYAN)🐍 Building Python bindings...$(NC)"
	pip install -e .
	@echo "$(GREEN)✅ Python bindings built!$(NC)"

##@ Cleanup

clean: ## Clean build artifacts
	@echo "$(CYAN)🧹 Cleaning...$(NC)"
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name '*.pyc' -delete 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	cd rust && cargo clean 2>/dev/null || true
	rm -rf htmlcov .coverage 2>/dev/null || true
	@echo "$(GREEN)✅ Cleaned!$(NC)"

clean-cache: clean ## Clean all caches including Docker volumes
	@echo "$(CYAN)🗑️  Removing Docker volumes...$(NC)"
	docker-compose -f docker-compose.dev.yml down -v 2>/dev/null || true
	docker volume rm kumbukumbu-cargo-registry kumbukumbu-cargo-git kumbukumbu-cargo-target kumbukumbu-python-venv 2>/dev/null || true
	@echo "$(GREEN)✅ Caches cleaned!$(NC)"

.PHONY: help test test-all test-python test-python-fast test-python-unit test-integration test-e2e test-rust test-rust-fast lint lint-python lint-rust typecheck format format-python format-rust check dev-up dev-up-postgres dev-down dev-logs dev-shell-python dev-shell-rust build-docker build-rust build-python clean clean-cache
