#!/bin/bash

# Exit immediately if a command exits with a non-zero status.
set -e

echo "🚀 Starting Q-Ternary VQC Backend..."

# Locate and activate virtual environment (no hardcoded absolute paths in public files)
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
    echo "📦 Virtual environment not found. Please run ./run.sh first to install dependencies."
    exit 1
fi

echo "🌐 Starting the Flask API server..."
export FLASK_ENV=development
export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd)/src"

echo "✅ Backend will run on http://127.0.0.1:5000"
echo "Press Ctrl+C to stop the server."

# Run Flask in the foreground
python3 src/api/app.py
