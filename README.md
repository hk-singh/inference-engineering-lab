# inference-engineering-lab

Hands-on experiments while reading *Inference Engineering* by Philip Kiely (Baseten Books),
building towards a tiny LLM inference engine on hand-written Triton kernels.
The four-week plan and checklist live in [PLAN.md](PLAN.md).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
modal setup            # one-time login; the free tier includes $30/month of GPU credit
```

## Running on a GPU

Every experiment runs as a module from the repo root, locally or on a Modal GPU:

```bash
modal run modal_run.py --script ch03/roofline.py --gpu L4     # results land in results/l4/
python -m ch03.roofline --quick                                # CPU smoke test
```

## Layout

| Path | What |
| --- | --- |
| `lab/` | shared helpers: GPU-aware timing (`bench.py`), spec-sheet peaks (`specs.py`) |
| `modal_run.py` | runs any script on a chosen cloud GPU and copies `results/` back |
| `ch02/kv_cache_calc.py` | reads a model's `config.json`, estimates KV-cache memory |
| `ch03/roofline.py` | matmul, decode-shaped and elementwise ops plotted against the GPU roofline |
| `results/<gpu>/` | measurements and plots from real runs |
| `tests/` | `pytest` |
| `.claude/skills/socratic-tutor/` | Jane Street's [Socratic tutor skill](https://github.com/janestreet/agent_skills) (MIT): say "teach me …" or "quiz me on …" |
| `TUTOR_STATE.md` | saved tutoring progress, one section per topic |

```bash
python ch02/kv_cache_calc.py --model Qwen/Qwen3-30B-A3B --context 128000 --batch 8
```

Gated models (e.g. Llama) need `huggingface-cli login` first.
