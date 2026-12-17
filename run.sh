#!/bin/bash

# Exit immediately if a command exits with a non-zero status.
set -e

echo "🚀 Initializing Iris-Image Pipeline..."

# 1. Locate and activate virtual environment (no hardcoded absolute paths in public files)
if [ -f ".env" ]; then
    set -a; source ".env"; set +a
fi

LOCAL_VENV=".venv"
if [ -n "${PYTHON_ENV:-}" ] && [ -d "$PYTHON_ENV" ]; then
    echo "🔄 Using PYTHON_ENV from .env: $PYTHON_ENV"
    source "$PYTHON_ENV/bin/activate"
elif [ -d "$LOCAL_VENV" ]; then
    echo "🔄 Using local virtual environment..."
    source "$LOCAL_VENV/bin/activate"
elif [ -d "../QT/.venv" ]; then
    echo "🔄 Using shared Q-Ternary virtual environment..."
    source "../QT/.venv/bin/activate"
else
    echo "📦 Creating Python virtual environment..."
    python3 -m venv "$LOCAL_VENV"
    source "$LOCAL_VENV/bin/activate"
    echo "📥 Installing dependencies (this may take a moment)..."
    pip install --upgrade pip
    pip install -r requirements.txt
fi

# 2. Run the hybrid quantum machine learning engine
echo "⚡ Running Hybrid QML Engine..."
echo "==============================================="
mkdir -p outputs models
export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd)/src"

TASK="${1:-mnist_multiclass}"
ENCODING="${2:-radix_pack}"
EPOCHS="${3:-5}"

python3 src/main.py \
  --task "$TASK" \
  --feature-mode dct_12 \
  --encoding "$ENCODING" \
  --n-train 200 \
  --n-test 200 \
  --epochs "$EPOCHS" \
  --batch-size 64 \
  --seed 42 \
  --include-qubit \
  --shap-samples 2 2>&1 | tee outputs/training_log.txt

echo -e "\n📊 Generating Performance Graphs automatically..."
python3 scripts/dev/generate_graphs.py --run-dir models/latest
