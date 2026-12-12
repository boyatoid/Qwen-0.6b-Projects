# hunt: local bug-hunting models as a tool for coding agents

`hunt` runs the suite's small specialist models over source files and returns ranked, structured
findings. Coding agents (Claude Code, OpenCode, any MCP client) call it through an MCP server
(`hunt-mcp`); people and scripts call the same thing through the `hunt` command.

Today it has one model, **memsafe**: it ranks C/C++ functions by how likely they are to hold a
memory-safety bug (out-of-bounds access, use after free, double free, NULL dereference, integer
overflow into a memory error). It is a ranking aid with modest accuracy, meant to tell an agent
which functions to read first, not to prove a bug exists:

| variant | held-out benchmark: buggy ranked above its fix (length-balanced) | top 5% of functions holds | CPU speed (4 cores) | peak memory |
|---|---|---|---|---|
| `qwen-ctrl-s42-onnx` (default; Qwen3-0.6B + LoRA, ONNX, CPU) | 62% [60, 64] | 31% of known bugs | ~330 tokens/s | ~1.9 GB (2.8 GB on a 10k-char function) |
| `qwen-ctrl-s42` (the same model in PyTorch; CPU, CUDA or MPS) | 62% [60, 64] | 31% of known bugs | ~180 tokens/s | ~4.4 GB |
| `qwen-ctrl-s42-w8` (int8 weights, ONNX, CPU) | 62% [59, 64] | not measured | ~250 tokens/s | ~1.15 GB (1.7 GB on a 10k-char function) |
| `enc-bal-ctrl-s42` (UniXcoder, 125M) | 58% [56, 60] | 29% of known bugs | ~1,100 tokens/s | ~1.7 GB |

The default is the best model exported to ONNX in full precision: its scores match the PyTorch
model (largest difference 0.001 on 200 benchmark functions) at about half the memory, with no
PyTorch needed. A median C function is about 350 tokens, so it scores about one function a second
on 4 CPU cores. ONNX variants always run on the CPU; for a GPU use `--variant qwen-ctrl-s42`.

`qwen-ctrl-s42-w8` is smaller still. It ranks functions as well as the default (benchmark ΔAUC
+0.0002) but scores bug/fix pairs about half a point lower (Δ −0.56 points [−1.19, +0.01]), which
just misses the pre-registered "no loss" rule, so it is opt-in. Neither ONNX build reaches the
1 GB target yet. Details: `tasks/memsafe/reports/quantization.md`.

## Install

From a checkout of this repo (the package reads `models/` and `tasks/memsafe/scripts/` from it):

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -e .
```

The weights are in the private Hugging Face repo `boyatoid/memsafe-runs`, so log in once with an
account that can read it, then download them (the default variant is about 2.4 GB; ONNX variants
are stored as plain files under `$HF_HOME/hunt/`, because ONNX Runtime will not read its weight
file through the Hugging Face cache's symlinks):

```bash
.venv/bin/hf auth login
```

```bash
.venv/bin/hunt fetch
```

To use weights you already have, point `HUNT_WEIGHTS_<VARIANT>` at the run folder (the one holding
`metrics.json`), e.g. `HUNT_WEIGHTS_QWEN_CTRL_S42=/path/to/qwen-ctrl-s42`.

## Use it from Claude Code

```bash
claude mcp add --transport stdio --scope user hunt -- /absolute/path/to/repo/.venv/bin/hunt-mcp
```

Or commit a project `.mcp.json`:

```json
{
  "mcpServers": {
    "hunt": {
      "type": "stdio",
      "command": "/absolute/path/to/repo/.venv/bin/hunt-mcp",
      "args": ["--threads", "4"],
      "env": {}
    }
  }
}
```

## Use it from OpenCode

In `opencode.json` (project root) or `~/.config/opencode/opencode.json`:

```json
{
  "mcp": {
    "hunt": {
      "type": "local",
      "command": ["/absolute/path/to/repo/.venv/bin/hunt-mcp", "--threads", "4"],
      "enabled": true,
      "timeout": 10000
    }
  }
}
```

OpenCode's `timeout` is how long it waits for the tool list (default 5 s); the server lists its
tools about 0.7 s after launch, because the model only loads on the first scan.

## Tools

| MCP tool | what it does |
|---|---|
| `memsafe_scan(path, top_k=10, min_percentile=0, functions=None)` | ranks the functions in a file or directory (C: `.c`; C++: `.cc .cpp .cxx .h .hh .hpp ...`) |
| `memsafe_scan_code(code, filename="snippet.c", top_k=10)` | the same for source text that is not on disk |
| `hunt_models()` | installed models, the variant in use, and its test results |

Every finding:

```json
{"file": "/repo/tests/fixtures/memsafe/bad/oob.c", "function": "read_record", "lines": [6, 13],
 "p_vuln": 0.0978, "percentile": 81.0, "bug_type": "oob",
 "type_probs": {"oob": 0.0504, "uaf": 0.0035, "double_free": 0.0074, "null_deref": 0.0136, "int_overflow": 0.0228},
 "hint_lines": []}
```

- `percentile`: the share of real-world C/C++ functions (23,562 PrimeVul validation functions)
  that scored lower. Read 95+ as "look here first". `p_vuln` itself is not a calibrated probability.
- `bug_type`: the most likely kind of bug, if there is one.
- `hint_lines` stays empty until line-level localisation is built.

The result also carries `scanned_functions`, `skipped` (files not scanned and why), `elapsed_ms`
and a `note` that states the model's accuracy, so an agent reading only the result knows how much
to trust it.

## From the command line

```bash
hunt scan src/ --top-k 20 --format text
```

```bash
hunt scan src/parser.c --function parse_hdr
```

`--variant enc-bal-ctrl-s42` picks the faster model; `--device cpu|cuda|mps` (GPU only with a
PyTorch variant), `--threads N` and
`--nice N` (default 10) keep it from slowing the machine down.

## How it behaves

- **Same scores as the benchmark.** Scoring goes through `tasks/memsafe/scripts/score_model.py`,
  the code behind every reported number. `tests/reproduce_scores.py` re-scores 60 PrimeVul
  validation functions and compares them with the stored training-time scores (max difference
  1.5e-5 for Qwen, 4.4e-4 for the encoder).
- **Functions** are split out with tree-sitter (`hunt/extract.py`): each function definition with
  a body, its name and line span, comments inside kept (as in the training data).
- **Lazy model.** The server loads the model on the first scan (about 5-7 s from a warm disk) and
  unloads it after 300 idle seconds (`--idle`), so it holds no memory between bursts of use.
- **Cache.** Scores are cached in `~/.cache/hunt/scores.sqlite` by variant and function text, so
  re-scanning a file only scores the functions that changed (`HUNT_NO_CACHE=1` turns it off).
- Directories are searched recursively, skipping hidden folders and `node_modules`; at most 5,000
  files and 2 MB per file.

## Checks

```bash
python3 tests/test_extract.py
```

```bash
python3 tests/mcp_roundtrip.py
```

```bash
python3 tests/reproduce_scores.py
```

`mcp_roundtrip.py` starts `hunt-mcp` over stdio as the agents do, calls all three tools, and scans
`tests/fixtures/memsafe/`: five buggy functions (`bad/`) and their fixed versions (`good/`), one
per bug type, with the same function names on both sides. The default model ranks the buggy
version higher in 5 of 5 pairs and the encoder in 4 of 5; five hand-written pairs are a smoke test,
not a measurement.
