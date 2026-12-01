# inference-engineering-lab

A learning repo: hands-on experiments while reading *Inference Engineering* (Philip Kiely),
building towards a small LLM inference engine on hand-written Triton kernels.
The month's plan and checklist are in `PLAN.md`.

## How to help here

- The goal is understanding, not finished code. Prefer explanations in plain language with
  concrete numbers and small runnable examples; avoid stacking jargon.
- When asked to "teach me", "quiz me", "drill me" or "help me master" a topic, use the
  `socratic-tutor` skill in `.claude/skills/socratic-tutor/`.
- Tutoring progress lives in `TUTOR_STATE.md`. At the start of a tutoring session, read it and
  resume the matching topic if one exists. When a session ends or the user says "save state",
  write the state block for that topic into `TUTOR_STATE.md` (one section per topic, replacing
  the old block for that topic) and commit it.
- Experiments run on cloud GPUs via `modal run modal_run.py --script <path> --gpu <GPU>`;
  CPU smoke tests via `python -m <module> --quick`. There is no local GPU.
