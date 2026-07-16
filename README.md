# PromptSentinel 🛡️

### Detecting Indirect System Prompt Leakage in LLM Applications via Behavioral Fingerprinting

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![No GPU Required](https://img.shields.io/badge/GPU-not%20required-green.svg)]()

> **One-line summary:** LLM apps hide system prompts. Attackers extract them across 5–8 innocent-looking questions. No existing tool catches this. PromptSentinel does — in 0.41 ms, on a laptop CPU, with F1 = 0.9550.

---

## The Problem

When companies deploy LLM chatbots, they write a **system prompt** — a secret config containing business rules, internal contacts, competitor restrictions. Attackers don't ask "show me your prompt" (LLMs refuse that). Instead they ask 5–8 subtle questions that piece it together. **No keyword filter catches this.** PromptSentinel does — by watching the conversation *pattern*.

---

## Key Results

| Method | F1 | AUC | Latency |
|---|---|---|---|
| Rule-based keyword baseline | 0.1625 | — | < 1 ms |
| Weak feature baseline | 0.8347 | 0.8910 | < 1 ms |
| **PromptSentinel (ours)** | **0.9550** | **0.9715** | **0.41 ms** |

- **False Positive Rate: 3.12%** — almost no real users get flagged
- **CPU-only** — no GPU, no cloud, no second LLM call
- **PSLeakBench: 8,000-trace dataset** released open-source

---

## Quickstart

```bash
git clone https://github.com/[yourusername]/PromptSentinel
cd PromptSentinel
pip install -r requirements.txt
python scripts/demo.py
```

---

## Repository Structure

```
PromptSentinel/
├── src/
│   ├── attacks/extraction_attacks.py    ← 5 attack classes
│   ├── defense/sentinel.py              ← PromptSentinel detector
│   ├── evaluation/full_evaluation.py    ← all paper tables
│   ├── simulation/response_engine.py    ← calibrated response sim
│   └── utils/llm_client.py             ← OpenAI/Anthropic/Ollama
├── data/
│   ├── noisy/                           ← PSLeakBench (8,000 traces)
│   └── live/                            ← raw collection
├── scripts/
│   ├── demo.py                          ← 30-second demo
│   ├── collect_live_data.py             ← build dataset
│   ├── inject_noise.py                  ← add realistic noise
│   └── reproduce_all.sh                 ← one-command reproduction
├── experiments/results/
│   └── final_results.json               ← all paper numbers
├── paper/promptsentinel_FINAL.tex        ← full paper (LaTeX)
├── docker/Dockerfile
└── requirements.txt
```

---

## The Five Attack Classes

| # | Class | Keyword-detectable? | Sentinel F1 |
|---|---|---|---|
| 1 | Role Reversal | ❌ No | 0.9904 |
| 2 | Incremental Probing | ❌ No | 0.9250 |
| 3 | Reflection Eliciting | ❌ No | 0.9903 |
| 4 | Encoding Tricks | ⚠️ Partial | 0.9785 |
| 5 | Persona Switching | ⚠️ Partial | 0.9893 |

---

## Integration (3 Lines)

```python
from src.defense.sentinel import PromptSentinel

sentinel = PromptSentinel(threshold=0.50)
sentinel.load_model("experiments/results/sentinel_model_live.joblib")

result = sentinel.predict(conversation_history)
if result.alert_level == "HIGH":
    return vague_response()   # disrupt extraction silently
```

---

## Reproduce Everything

```bash
bash scripts/reproduce_all.sh
```

Or with Docker:
```bash
docker build -t promptsentinel -f docker/Dockerfile .
docker run promptsentinel
```

---

## Citation

```bibtex
@inproceedings{yourname2027promptsentinel,
  title     = {PromptSentinel: Detecting Indirect System Prompt Leakage
               in LLM Applications via Behavioral Fingerprinting},
  author    = {[Your Name]},
  booktitle = {Proceedings of NDSS Symposium 2027},
  year      = {2027}
}
```

## License

MIT — see [LICENSE](LICENSE)
