# Contributing to PromptSentinel

Thank you for your interest in contributing!

## Ways to Contribute

1. **Add a new attack class** — implement in `src/attacks/extraction_attacks.py`
2. **Add a new feature** — add to `src/defense/sentinel.py` and update `FEATURE_NAMES`
3. **Add live LLM evaluation** — extend `scripts/collect_live_data.py` with `--mode live`
4. **Fix bugs** — open an issue first, then submit a PR
5. **Improve docs** — always welcome

## Development Setup

```bash
git clone https://github.com/[yourusername]/PromptSentinel
cd PromptSentinel
pip install -r requirements.txt
python scripts/demo.py   # verify it works
```

## Pull Request Checklist

- [ ] Code runs without errors (`python scripts/demo.py`)
- [ ] New features have docstrings
- [ ] Results are reproducible (fixed random seeds)
- [ ] README updated if user-facing behavior changed

## Code Style

- Python: follow PEP 8, max line length 100
- All random operations must use a seed parameter
- No hardcoded API keys anywhere
