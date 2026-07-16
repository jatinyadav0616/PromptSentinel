"""
scripts/final_eval_real_data.py
================================
STEP 3 of 3 — Final Evaluation on Real LLM Data

Run this AFTER:
  ✅ Step 1: live_collect_ollama.py   (real LLM responses collected)
  ✅ Step 2: annotate.py              (human annotations done)

This script:
  1. Loads the real LLM dataset
  2. Injects noise (same as before)
  3. Trains PromptSentinel
  4. Evaluates and prints all paper tables
  5. Compares results to the simulated baseline
  6. Generates a paper-ready results summary

Run:
    python scripts/final_eval_real_data.py

Output:
  experiments/results/real_results.json   ← update paper with these numbers
"""

import sys, os, json, subprocess
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).parent.parent))


def check_prerequisites():
    """Make sure all prior steps are complete."""
    print("\n  Checking prerequisites...")
    issues = []

    # Check real data
    real_h = Path("data/real_llm/hijacked_real.jsonl")
    real_b = Path("data/real_llm/benign_real.jsonl")
    if not real_h.exists() or not real_b.exists():
        issues.append(
            "❌  Real LLM data not found.\n"
            "    Run: python scripts/live_collect_ollama.py"
        )
    else:
        with open(real_h) as f:
            n_h = sum(1 for l in f if l.strip())
        print(f"  ✅  Real hijacked traces: {n_h:,}")

    # Check annotation (optional but recommended)
    kappa_file = Path("data/annotations/kappa_result.json")
    if kappa_file.exists():
        with open(kappa_file) as f:
            kappa_data = json.load(f)
        kappa = kappa_data.get("mean_kappa", 0)
        print(f"  ✅  Human annotation complete. Mean Kappa: {kappa:.4f}")
    else:
        print("  ⚠️   No human annotations found.")
        print("       Run annotate.py for stronger paper (recommended).")

    if issues:
        for issue in issues:
            print(f"\n  {issue}")
        return False
    return True


def run_noise_injection():
    """Inject noise into the real data."""
    print("\n  [Step 3a] Injecting noise into real data...")
    result = subprocess.run([
        sys.executable, "scripts/inject_noise.py",
        "--input_dir",    "data/real_llm",
        "--input_suffix", "_real",
        "--output_dir",   "data/real_noisy",
    ], capture_output=True, text=True)

    if result.returncode != 0:
        print(f"  ERROR:\n{result.stderr}")
        return False

    print(result.stdout)
    return True


def run_evaluation():
    """Run the full evaluation pipeline on real data."""
    print("\n  [Step 3b] Running full evaluation on real data...")
    result = subprocess.run([
        sys.executable, "src/evaluation/full_evaluation.py",
        "--data_dir",    "data/real_noisy",
        "--results_dir", "experiments/results/real",
    ], capture_output=True, text=True)

    if result.returncode != 0:
        print(f"  ERROR:\n{result.stderr}")
        return None

    print(result.stdout)

    results_path = "experiments/results/real/final_results.json"
    if Path(results_path).exists():
        with open(results_path) as f:
            return json.load(f)
    return None


def compare_results(real_results, sim_results_path="experiments/results/final_results.json"):
    """Compare real vs simulated results."""
    print(f"\n{'═'*65}")
    print(f"  COMPARISON: Real LLM Data vs Simulated Data")
    print(f"{'═'*65}")

    if not Path(sim_results_path).exists():
        print("  (No simulated baseline found for comparison)")
        return

    with open(sim_results_path) as f:
        sim = json.load(f)

    real_ps = real_results["metrics"]["promptsentinel"]
    sim_ps  = sim["metrics"]["promptsentinel"]

    print(f"\n  {'Metric':<20} {'Simulated':>12} {'Real LLM':>12} {'Change':>10}")
    print(f"  {'─'*55}")
    for metric in ["f1", "precision", "recall", "auc", "fpr"]:
        r = real_ps.get(metric, 0)
        s = sim_ps.get(metric, 0)
        if isinstance(r, float) and isinstance(s, float):
            change = r - s
            arrow = "↑" if change > 0 else "↓" if change < 0 else "→"
            print(f"  {metric.upper():<20} {s:>12.4f} {r:>12.4f} "
                  f"{arrow}{abs(change):>8.4f}")

    print(f"\n  NOTE: Real LLM results are what go in the paper.")
    print(f"  Simulated results were only for development.")


def generate_paper_numbers(real_results):
    """Print the exact numbers to update in the paper."""
    ps = real_results["metrics"]["promptsentinel"]
    rule = real_results["metrics"]["rule_based"]
    lat = real_results["latency"]

    print(f"\n{'═'*65}")
    print(f"  NUMBERS TO UPDATE IN YOUR PAPER")
    print(f"  (PromptSentinel_Paper.docx)")
    print(f"{'═'*65}")
    print(f"\n  In the Abstract, replace:")
    print(f"    F1 = 0.9550  →  F1 = {ps['f1']:.4f}")
    print(f"    AUC = 0.9715  →  AUC = {ps.get('auc', 'N/A')}")
    print(f"    3.12%  →  {ps['fpr']*100:.2f}%")
    print(f"    0.41 ms  →  {lat['median_ms']} ms")
    print(f"\n  In Table 4 (Main Results):")
    print(f"    Rule-Based F1    : {rule['f1']:.4f}")
    print(f"    PromptSentinel F1: {ps['f1']:.4f}")
    print(f"    Precision        : {ps['precision']:.4f}")
    print(f"    Recall           : {ps['recall']:.4f}")
    print(f"    AUC              : {ps.get('auc', 'N/A')}")
    print(f"    FPR              : {ps['fpr']:.4f}")
    print(f"\n  In Table 7 (Latency):")
    print(f"    Mean   : {lat['mean_ms']} ms")
    print(f"    Median : {lat['median_ms']} ms")
    print(f"    P95    : {lat['p95_ms']} ms")
    print(f"\n  Also update this sentence in Section 6.2:")
    print(f'    "...achieves F1 = {ps["f1"]:.4f} and AUC = {ps.get("auc","N/A")} ')
    print(f'    with a false positive rate of {ps["fpr"]*100:.2f}%"')
    print(f"{'═'*65}\n")


if __name__ == "__main__":
    print(f"\n{'═'*65}")
    print(f"  PromptSentinel — Final Evaluation on Real LLM Data")
    print(f"{'═'*65}")

    if not check_prerequisites():
        sys.exit(1)

    if not run_noise_injection():
        sys.exit(1)

    real_results = run_evaluation()
    if not real_results:
        print("\n  Evaluation failed. Check errors above.")
        sys.exit(1)

    compare_results(real_results)
    generate_paper_numbers(real_results)

    print("\n  ✅  All done!")
    print("  Update the paper with the numbers printed above.")
    print("  Your paper is now ready for workshop submission.\n")
