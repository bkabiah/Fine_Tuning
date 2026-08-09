#!/bin/bash
# ============================================================
# Training Script for German Sentiment Fine-Tuning
# ============================================================

set -e  # Exit on error

echo "=========================================="
echo "🚀 Starting German LLM Fine-Tuning"
echo "=========================================="

# Check if virtual environment is activated
if [ -z "$VIRTUAL_ENV" ]; then
    echo "⚠️  Warning: No virtual environment detected."
    echo "   Recommended: source venv/bin/activate"
    echo ""
fi

# Default config
CONFIG=${1:-"configs/training_config.yaml"}

echo "📋 Using config: $CONFIG"

# Optional: Set HuggingFace token
# export HF_TOKEN="your_token_here"

# Optional: Set Weights & Biases API key
# export WANDB_API_KEY="your_key_here"

# Run training
python src/train.py \
    --config "$CONFIG" \
    "$@"

echo ""
echo "=========================================="
echo "✅ Training complete!"
echo "=========================================="
