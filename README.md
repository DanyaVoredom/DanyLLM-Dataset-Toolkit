# DanyLLM Dataset Toolkit

Dependency-free Python 3.10+ CLI for conversational SFT data.

```sh
python toolkit.py input.jsonl other.json --output prepared --eval-ratio 0.05
python -m unittest -v
```

Supports JSON arrays, JSONL, OpenAI messages and basic ShareGPT. Validates tool-call IDs and JSON arguments, merges inputs, exact SHA-256 deduplication, character filtering, deterministic train/eval split and rejection counts. Output directory must not exist. Accepted rows are held in RAM. No full language classifier or tokenizer yet. Tool schema semantics are not validated. Review dataset licenses before training.

Beta options: --language ru/en (script heuristic, not language identification), --near-threshold 0.85 (optional quadratic trigram Jaccard; skips tool examples). Tokenizer still not bundled.
