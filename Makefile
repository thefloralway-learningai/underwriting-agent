# ==========================================
# PROJECT CONFIGURATION
# ==========================================
PYTHON_VERSION = 3.11
VENV_DIR = .venv
LLM_MODEL = qwen2.5:14b
EMBED_MODEL = nomic-embed-text
DB_DIR = chroma_db

# Required libraries
Lnderred langgraph langchain-community langchain-chroma senteentence-transformers chromadb ollama streamlit pypdf

# ==========================================
# COMMANDS (TARGETS)
# ==========================================
.PHONY: all help setup run clean clean-all check-uv

# Default command when running 'make'
help:
	@echo "🛠️  UNDERWRITING AGENT PROJECT MANAGEMENT"
	@echo "----------------------------------------"
	@echo "make setup   : Install environment (uv, venv, libs) and pull Models."
	@echo "make run     : Run the Streamlit application."
	@echo "make clean   : Remove cache and database (keeps the environment)."
	@echo "make nuke    : DESTROY EVERYTHING (venv, db, cache) - Reset to zero."

# 1. Check and install uv if missing
check-uv:
	@command -v uv >/dev/null 2>&1 || { echo "Installing uv..."; curl -LsSf https://astral.sh/uv/install.sh | sh; }

# 2. Setup the entire environment
setup: check-uv
	@echo "🚀 Initializing project..."
	@uv init --python $(PYTHON_VERSION) --no-workspace || true
	@echo "📦 Creating virtual environment and installing libraries..."
	@uv venv
	@uv pip install $(LIBS)
	@echo "🧠 Pulling AI models to Ollama (this may take a few minutes)..."
	@ollama pull $(LLM_MODEL)
	@ollama pull $(EMBED_MODEL)
	@echo "✅ Setup complete! Type 'make run' to start."

# 3. Run the application
run:
	@echo "🔥 Starting the Agent..."
	@# 'uv run' automatically activates the venv
	@uv run streamlit run app.py

# 4. Light cleanup (Remove DB to re-test)
clean:
	@echo "🧹 Cleaning up Database and Cache..."
	@rm -rf $(DB_DIR)
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@echo "✅ Temporary data cleaned."

# 5. Deep clean (Uninstall the project)
nuke:
	@echo "⚠️  WARNING: Deleting virtual environment and all data..."
	@rm -rf $(VENV_DIR)
	@rm -rf $(DB_DIR)
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@rm -f .python-version
	@echo "✅ Project reset to initial state (only code remains)."