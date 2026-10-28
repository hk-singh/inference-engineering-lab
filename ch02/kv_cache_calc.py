"""Read a model's config.json from Hugging Face and estimate its KV cache size.

Each layer stores one key and one value vector per KV head for every token,
so the per-token cost is:

    2 (K and V) * num_layers * num_kv_heads * head_dim * bytes_per_value

Usage:
    python kv_cache_calc.py
    python kv_cache_calc.py --model meta-llama/Llama-3.1-8B-Instruct --context 128000
"""

import argparse

from transformers import AutoConfig


def kv_bytes_per_token(cfg, bytes_per_value: int) -> int:
    num_heads = cfg.num_attention_heads
    num_kv_heads = getattr(cfg, "num_key_value_heads", None) or num_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // num_heads
    return 2 * cfg.num_hidden_layers * num_kv_heads * head_dim * bytes_per_value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--context", type=int, default=32_000, help="tokens per request")
    parser.add_argument("--batch", type=int, default=1, help="concurrent requests")
    parser.add_argument("--bytes", type=int, default=2, help="2 for FP16/BF16, 1 for FP8")
    args = parser.parse_args()

    cfg = AutoConfig.from_pretrained(args.model)
    print(f"model:        {args.model}")
    print(f"architecture: {cfg.architectures}")
    print(f"hidden_size:  {cfg.hidden_size}")
    print(f"layers:       {cfg.num_hidden_layers}")
    print(f"attn heads:   {cfg.num_attention_heads}")
    print(f"kv heads:     {getattr(cfg, 'num_key_value_heads', None) or cfg.num_attention_heads}")
    print(f"vocab_size:   {cfg.vocab_size}")
    print(f"max context:  {getattr(cfg, 'max_position_embeddings', 'n/a')}")

    per_token = kv_bytes_per_token(cfg, args.bytes)
    total = per_token * args.context * args.batch
    print(f"\nKV cache: {per_token / 1024:.1f} KB per token")
    print(f"          {total / 1e9:.2f} GB for {args.batch} x {args.context:,}-token requests")


if __name__ == "__main__":
    main()
