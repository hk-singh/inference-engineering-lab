# Project: a tiny LLM inference engine on my own GPU kernels

**Goal:** by the end of four weeks, run Qwen2.5-0.5B's decode loop on Triton kernels I wrote myself
(RMSNorm, fused SwiGLU, FlashAttention-style attention with a KV cache), benchmark it against
PyTorch and Hugging Face `generate`, and explain every number using the roofline model.

**Budget:** ~10–12 hours/week. GPU time on Modal's free tier ($30/month credit, per-second billing):
an L4 is ~$0.80/hour, so ~35 GPU-hours/month. One ~1-hour H100 session (~$4) in week 4.

**Rule of the project:** nothing is "understood" until it has a script, a measurement and a
one-paragraph explanation in `NOTES.md` of why the number came out the way it did.

---

## Week 1 — See the GPU before programming it (`ch03/`)

Read / watch
- [ ] [Modal GPU Glossary](https://modal.com/gpu-glossary/readme): SM, warp, thread block, shared memory, tensor core, memory hierarchy
- [ ] Horace He, *Making Deep Learning Go Brrrr From First Principles* (compute vs. memory vs. overhead)
- [ ] Book chapter 3 alongside

Build
- [ ] Sasha Rush's [GPU Puzzles](https://github.com/srush/GPU-Puzzles) (Colab), at least puzzles 1–10: thread indexing, guards, blocks, shared memory, reductions
- [ ] `modal setup`, then run `ch03/roofline.py` on an L4 and a T4
- [ ] Read the plot: which ops sit on the bandwidth slope, which reach the compute ceiling?
- [ ] Find the batch size where decode-shaped matmuls flip from memory-bound to compute-bound, and compare it with the GPU's ops:byte ratio

Done when: I can explain, from my own plot, why LLM decode is memory-bound and why batching fixes it.

## Week 2 — First real Triton kernels (`ch04/`)

Read / build
- [ ] Triton tutorials 01–03 (vector add, fused softmax, matmul): retype them, change block sizes, re-benchmark
- [ ] Simon Boehm's CUDA matmul worklog (each optimisation step = one lecture concept)
- [ ] `rmsnorm.py`: Triton RMSNorm kernel + correctness test vs. PyTorch + benchmark
- [ ] `swiglu.py`: fused gate · SiLU · up kernel + test + benchmark vs. unfused PyTorch
- [ ] Plot both on the week-1 roofline

Done when: both kernels pass `torch.testing.assert_close` and the fused SwiGLU beats unfused PyTorch, with the reason written down.

## Week 3 — FlashAttention (`ch05/`)

- [ ] Umar Jamil's FlashAttention-from-first-principles video (Triton); derive online softmax on paper first
- [ ] `naive_attention.py`: materialise the N×N matrix; record peak memory at 1k / 4k / 16k tokens
- [ ] `flash_attention.py`: tiled forward pass in Triton (causal), checked against `F.scaled_dot_product_attention`
- [ ] Benchmark time + peak memory vs. naive and vs. PyTorch SDPA

Done when: my kernel is correct, its memory grows linearly with sequence length, and I can point at the line where the N×N matrix stops existing.

## Week 4 — The engine (`engine/`)

- [ ] Load Qwen2.5-0.5B safetensors directly; write the forward pass myself (embedding → 24 blocks → LM head)
- [ ] Swap in my kernels; whole-model output matches Hugging Face logits
- [ ] KV cache + a decode attention kernel (1 query × cached K/V)
- [ ] Sampling (temperature / top-k / top-p) and a `generate()` loop
- [ ] Benchmark TTFT and tokens/sec vs. HF `generate` on L4, then H100; explain the gap with the roofline
- [ ] Write-up in `README.md`: what I built, the numbers, what surprised me

Stretch: read [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) and add paged KV-cache blocks or static batching.

---

## Running anything on a GPU

```bash
pip install -r requirements.txt
modal setup                                             # once, opens a browser to log in
modal run modal_run.py --script ch03/roofline.py --gpu L4
modal run modal_run.py --script ch03/roofline.py --gpu H100 --args "--quick"
```

Files the script writes to `results/` on the GPU box are copied back to `results/<gpu>/` locally.
