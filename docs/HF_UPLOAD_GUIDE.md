# Hugging Face, Parquet & Zenodo DOI Upload Guide

## 1. Local Prerequisites (Zero Cost)
```bash
pip install -U pyarrow datasets mlcroissant huggingface_hub
```

## 2. Build Explicit-Schema Parquet, Refresh Checksums & Validate
```bash
python scripts/build_parquet.py
python scripts/update_checksums.py
python scripts/validate.py
mlcroissant validate --jsonld croissant.json
```
*(Important: keep `.gitattributes` enforcing LF endings — Windows CRLF breaks `checksums.sha256`.)*

## 3. Publish Mirror on GitHub + Tag `v1.0.0`
```bash
git init
git add .
git commit -m "feat: initial release v1.0.0 of checksave-ru-nutrition-bench"
git branch -M main
gh repo create slavasayver/checksave-ru-nutrition-bench --public --source=. --push
git tag -a v1.0.0 -m "checksave-ru-nutrition-bench v1.0.0"
git push origin v1.0.0
```

## 4. Upload to Hugging Face Hub
Never commit your token! Export via environment variable:
- **PowerShell:** `$env:HF_TOKEN="hf_your_write_token"`
- **Bash:** `export HF_TOKEN="hf_your_write_token"`

```python
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo("slavasayver/checksave-ru-nutrition-bench", repo_type="dataset", exist_ok=True)
api.upload_folder(
    folder_path=".",
    repo_id="slavasayver/checksave-ru-nutrition-bench",
    repo_type="dataset",
    ignore_patterns=[".git/**", "__pycache__/**", "*.pyc", ".venv/**"]
)
```

Verify loading & HF Dataset Viewer:
```python
from datasets import load_dataset
ds = load_dataset("slavasayver/checksave-ru-nutrition-bench", "nl_food_log_eval")
print(ds)
```
Compare your `croissant.json` with HF's auto-generated version:
`https://huggingface.co/api/datasets/slavasayver/checksave-ru-nutrition-bench/croissant`

## 5. Mint a Free Persistent DOI on Zenodo
1. Log in at https://zenodo.org via GitHub.
2. Open **GitHub** settings inside Zenodo → toggle ON `slavasayver/checksave-ru-nutrition-bench`.
3. Create a GitHub Release on tag `v1.0.0` (Zenodo automatically archives it and mints `10.5281/zenodo.XXXXXXX`).
4. Paste the **real** minted DOI into `CITATION.cff`, `README.md`, and push a docs patch (`v1.0.1` only if changing data).

## 6. Run Real LLMs (Optional, After Publishing)
```bash
# Track A (closed-book) on local Ollama
python scripts/eval_llm.py --mode closed_book --base-url http://localhost:11434/v1 --model qwen2.5:7b --split test --out results_qwen7b_closed.json

# Track B1 (BM25/char-TF-IDF RAG) on OpenRouter free tier
API_KEY=$OPENROUTER_KEY python scripts/eval_llm.py --mode kb_rag_tfidf --base-url https://openrouter.ai/api/v1 --model meta-llama/llama-3.3-70b-instruct:free --split test --out results_llama70b_rag.json

# Paired bootstrap significance test
python scripts/compare_runs.py results_qwen7b_closed.json results_llama70b_rag.json
```
