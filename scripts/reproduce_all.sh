#!/bin/bash
# reproduce_all.sh — Run everything from scratch in one command
# Estimated time: ~3 minutes on any modern CPU laptop

set -e

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║   PromptSentinel — Full Reproducibility Run     ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""

# Step 1: Install dependencies
echo "[1/4] Installing dependencies..."
pip install -r requirements.txt -q

# Step 2: Build dataset
echo "[2/4] Building PSLeakBench dataset (synthetic mode, no API needed)..."
python scripts/build_dataset.py --mode synthetic --n_per_class 800 --output_dir data

# Step 3: Run full evaluation
echo "[3/4] Running full evaluation pipeline..."
python src/evaluation/run_eval.py --data_dir data --results_dir experiments/results

# Step 4: Run demo
echo "[4/4] Running interactive demo..."
python scripts/demo.py

echo ""
echo "All done! Results saved to experiments/results/evaluation_results.json"
echo ""
