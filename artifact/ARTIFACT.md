# Artifact Evaluation Guide

Paper: "PromptSentinel: Detecting Indirect System Prompt Leakage
        in LLM Applications via Behavioral Fingerprinting"

## Claims This Artifact Supports

| Claim | Location in Paper | Script to Reproduce |
|---|---|---|
| PromptSentinel F1 = 0.847 | Table 2 | `python src/evaluation/run_eval.py` |
| Rule-based baseline F1 = 0.312 | Table 2 | same |
| Median detection latency < 12ms | Table 3 | same |
| Attack success rate per class | Table 4 | same |
| Optimal threshold ~0.50 | Figure 3 | same (threshold sweep in results JSON) |

## System Requirements

- Python 3.10 or higher
- 2 GB RAM minimum
- No GPU required
- Internet connection NOT required (synthetic dataset mode)
- Estimated runtime: 3–5 minutes

## Setup Instructions

```bash
git clone https://github.com/yourusername/PromptSentinel
cd PromptSentinel
pip install -r requirements.txt
bash scripts/reproduce_all.sh
```

## Expected Output

After `reproduce_all.sh`, you should see a table like:

```
Method                         F1   Precision   Recall    AUC    FPR
----------------------------------------------------------------------
Rule-Based Baseline          0.31x     0.xxx    0.xxx    N/A   0.xxx
Weak Feature Baseline        0.6xx     0.xxx    0.xxx   0.xxx  0.xxx
PromptSentinel (Ours)        0.8xx     0.xxx    0.xxx   0.xxx  0.xxx
```

Exact numbers may vary slightly due to random seed variation in
synthetic data generation (within ±0.02 F1).

## Using Docker (Fully Isolated)

```bash
cd docker
docker build -t promptsentinel .
docker run promptsentinel
```

## Contact

If anything fails, open a GitHub Issue.
