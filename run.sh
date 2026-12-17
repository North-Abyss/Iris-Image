#!/usr/bin/env bash
# ==============================================================================
# Unified Iris-Image Runner (PT-aligned)
# Usage:
#   ./run.sh                                        Show this help (no training)
#   ./run.sh --train [TASK] [ENCODING] [EPOCHS]     Run QML training + graphs
#   ./run.sh --app                                  Launch Flask web studio
#   ./run.sh --test [--only <module>]               Run unittest suite
#   ./run.sh -h | --h | --help                      Show this help
# ==============================================================================
set -e

activate_env() {
    if [ -f ".env" ]; then
        set -a; source ".env"; set +a
    fi

    if [ -n "${PYTHON_ENV:-}" ] && [ -d "$PYTHON_ENV" ]; then
        echo "🔄 Using PYTHON_ENV from .env: $PYTHON_ENV"
        source "$PYTHON_ENV/bin/activate"
    elif [ -d ".venv" ]; then
        echo "🔄 Using local virtual environment..."
        source ".venv/bin/activate"
    elif [ -d "../QT/.venv" ]; then
        echo "🔄 Using shared Q-Ternary virtual environment..."
        source "../QT/.venv/bin/activate"
    else
        echo "📦 Creating local Python virtual environment..."
        python3 -m venv ".venv"
        source ".venv/bin/activate"
        pip install --upgrade pip
        pip install -r requirements.txt
    fi
}

usage_text() {
    cat <<'EOF'
Iris-Image Unified Runner

Usage:
  ./run.sh                                Show this help (no training)
  ./run.sh --train [TASK] [ENC] [EPOCHS]  Train Qutrit/Qubit VQC + generate graphs
  ./run.sh --app                          Start interactive Flask Web Studio
  ./run.sh --test [--only <test_module>]  Run unittest suite (tests/)
  ./run.sh -h | --h | --help              Show this help message
EOF
}

show_help() {
    usage_text
    exit 0
}

MODE="help"
ONLY_TEST=""
ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --app) MODE="app"; shift ;;
        --test) MODE="test"; shift ;;
        --train) MODE="train"; shift ;;
        --only)
            if [ -z "${2:-}" ] || [[ "$2" == -* ]]; then
                echo "Error: --only requires a test module name." >&2
                exit 2
            fi
            ONLY_TEST="$2"; shift 2 ;;
        -h|--h|--help) show_help ;;
        -*)
            echo "Error: unknown option '$1'." >&2
            usage_text >&2
            exit 2 ;;
        *) ARGS+=("$1"); shift ;;
    esac
done

if [ "$MODE" = "help" ]; then
    usage_text
    exit 0
fi

activate_env
export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd)/src"

case "$MODE" in
    app)
        PORT="${PORT:-5000}"
        echo "🌐 Starting Iris-Image Web Studio on http://127.0.0.1:${PORT} ..."
        exec python3 src/api/app.py
        ;;
    test)
        echo "🧪 Running Iris-Image test suite..."
        if [ -n "$ONLY_TEST" ]; then
            exec python3 -m unittest "tests.${ONLY_TEST}" -v
        else
            exec python3 -m unittest discover -s tests -p "test_*.py" -v
        fi
        ;;
    train)
        echo "⚡ Running Hybrid QML Engine..."
        mkdir -p outputs models
        TASK="${ARGS[0]:-mnist_multiclass}"
        ENCODING="${ARGS[1]:-radix_pack}"
        EPOCHS="${ARGS[2]:-5}"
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
        echo -e "\n📊 Generating Performance Graphs..."
        python3 scripts/dev/generate_graphs.py --run-dir models/latest
        ;;
esac
