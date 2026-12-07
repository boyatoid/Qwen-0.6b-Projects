# Qwen-0.6b-Projects

Projects built on `Qwen/Qwen3-0.6B`, framed as AI-security work. **Each project lives on
its own branch.** `main` only holds this index.

| Branch | Project | Status |
|---|---|---|
| [`Spam-Or-Ham`](../../tree/Spam-Or-Ham) | SMS spam/ham classifier. A LoRA finetune of Qwen3-0.6B that treats the training data and the inputs as attack surfaces: data forensics on a poisoned dataset, baselines, paired significance tests, backdoor and evasion attacks, and defences. | Phases 1–5 done; writeup pending |
| [`Sec-Suite`](../../tree/Sec-Suite) | A suite of small specialist bug-hunting models that bigger models call locally (CLI / MCP). First model: `memsafe`, which flags memory-safety bugs in C/C++ (Rust/Go `unsafe` later). | Planning |

## Getting a project

```bash
git clone -b Spam-Or-Ham https://github.com/boyatoid/Qwen-0.6b-Projects
```

```bash
git clone -b Sec-Suite https://github.com/boyatoid/Qwen-0.6b-Projects
```

Each branch has its own `README.md` and `PLAN.md`.

## History
This repository was previously `Qwen-0.6b-Spam-Or-Ham`, and `main` held the spam/ham
project. That project now lives, unchanged and with its full history, on `Spam-Or-Ham`.
