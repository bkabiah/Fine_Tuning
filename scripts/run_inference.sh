#!/bin/bash
# ============================================================
# Inference Script for German Sentiment Analysis
# ============================================================

set -e

echo "=========================================="
echo "🧠 German Sentiment Inference"
echo "=========================================="

MODEL_PATH=${1:-"outputs/german-sentiment-mistral-7b/final"}
MODE=${2:-"ui"}  # ui, cli, or batch

echo "📦 Model path: $MODEL_PATH"
echo "🔧 Mode: $MODE"

if [ "$MODE" = "ui" ]; then
    echo "🌐 Starting Gradio web interface..."
    python src/inference.py \
        --model_path "$MODEL_PATH" \
        --ui \
        --share

elif [ "$MODE" = "cli" ]; then
    echo "💬 Interactive CLI mode. Type 'exit' to quit."
    python src/inference.py \
        --model_path "$MODEL_PATH"

elif [ "$MODE" = "batch" ]; then
    echo "📊 Running batch inference..."
    python src/inference.py \
        --model_path "$MODEL_PATH" \
        --batch \
        --output "results/batch_results.json"

else
    echo "❌ Unknown mode: $MODE"
    echo "Usage: ./scripts/run_inference.sh [model_path] [ui|cli|batch]"
    exit 1
fi

echo ""
echo "=========================================="
echo "✅ Inference complete!"
echo "=========================================="
