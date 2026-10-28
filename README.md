# inference-engineering-lab

Hands-on experiments while reading *Inference Engineering* by Philip Kiely (Baseten Books).
One folder per chapter.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## ch02 — Models

`kv_cache_calc.py` reads a model's `config.json` from Hugging Face, prints the architecture
fields that matter for inference, and estimates KV cache memory per token and per request.

```bash
python ch02/kv_cache_calc.py
python ch02/kv_cache_calc.py --model Qwen/Qwen3-30B-A3B --context 128000 --batch 8
```

Gated models (e.g. Llama) need `huggingface-cli login` first.
