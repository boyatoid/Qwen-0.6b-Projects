# Shrinking Qwen for the harness (Dec 11–12)

**Goal (user):** "If we can shrink qwen without degrading performance let's do that."
The harness ran `qwen-ctrl-s42` (Qwen3-0.6B + LoRA, the best single model) in fp32 PyTorch:
about 4.4 GB peak memory on a 4-core CPU, against a budget of about 1 GB on an 8 GB machine.

**Verdict: neither shrunk model passed the pre-registered rule. fp32 stays the harness default.**
The second method (weight-only int8, `w8`) missed by 0.19 points; it stays available as an
opt-in variant with its cost documented below.

## The rule (PLAN.md, committed before any benchmark score of each model existed)

On the 2,640-pair SecVulEval benchmark, against the stored scores of `qwen-ctrl-s42`:
- Δ length-balanced pair accuracy: 95% CI lower bound ≥ −0.01 (one point);
- ΔAUC: 95% CI lower bound ≥ −0.01;
- peak memory ≤ about 1.2 GB for a typical scan.

All three must hold. One retry was allowed for the first method; no retry for the second.

## Outcome for the harness (Dec 12, user's choice)

The harness default is now `qwen-ctrl-s42-onnx`: the same model exported to ONNX in full
precision, not quantised. On the first 200 benchmark rows it matches the stored scores (max |Δ|
0.0010; one of 100 pairs flips, a near-tie whose stored scores differ by under 0.002). Peak memory
for the 10-function fixture scan is 1.9 GB (2.8 GB for one 10.8k-char function), against ~4.4 GB
for PyTorch, at ~330 tokens/s. The PyTorch variant stays for GPUs; w8 stays opt-in.

## Results

| model | file | Δ length-balanced pair acc [95% CI] | ΔAUC [95% CI] | order flips | verdict |
|---|---|---|---|---|---|
| dynamic int8 (weights and activations) | 602 MB | −0.055 [−0.081, −0.026] | −0.000 [−0.005, +0.004] | 912 / 2,640 | **fail** |
| dynamic int8, MatMul only (retry) | — | not run on the benchmark (failed the same dev check) | | | **fail** |
| **w8**: weight-only int8, fp16 embedding, fp32 head | 770 MB | **−0.0056 [−0.0119, +0.0001]** | +0.0002 [−0.0001, +0.0005] | 48 / 2,640 | **fail (narrowly)** |

Length-balanced pair accuracy: reference 0.621 [0.598, 0.643], w8 0.616 [0.593, 0.637].
The loss is on the pairs where the buggy side is longer (599 pairs): 0.560 → 0.549; buggy-shorter
pairs are unchanged (0.683 → 0.682). McNemar on thresholded calls: 14 vs 9, p = 0.40.

**w8, reported only:** Spearman with the reference 0.99987; |Δ score| median 0.0007, p99 0.022,
max 0.040; median shift of 0.26 percentile points (p95 1.7), so the harness's percentile table
from fp32 still fits. The w8 model ranks functions as well as fp32 (ΔAUC +0.0002, ΔAP +0.0003);
what it changes is the order within a handful of close bug/fix pairs.

**Why dynamic int8 failed:** it quantises activations with one scale per tensor, and Qwen has
large activation outliers. High scores collapsed (0.83 → 0.14). A 60-row validation check missed
it because those rows all scored low; the 100-row dev sample used for w8 deliberately included the
60 highest-scored validation rows.

## Development checks (PrimeVul valid, 100 rows: 60 highest-scored + 40 random; never the benchmark)

| variant | top-60 median \|Δ\| | top-60 max | random-40 max | note |
|---|---|---|---|---|
| dynamic int8 | 0.227 | 0.505 | 0.338 | |
| dynamic int8, MatMul only | 0.249 | 0.598 | 0.438 | the retry; failed here, skipped |
| w8, fp32 embedding | 0.0041 | 0.0132 | 0.0118 | |
| **w8, fp16 embedding** | identical | | | chosen |
| w8, 4-bit embedding | 0.0061 | 0.0405 | | 556 MB, 959 MB RSS |
| w8, int8 compute (accuracy_level 4) | 0.0085 | 0.036 | | faster, 1,350 MB RSS |

The fp32 ONNX export (before any quantisation) matches PyTorch: max |Δ| ≤ 1.2e-7 on 50 valid
functions in every export, and ≤ 0.002 on 40 benchmark rows.

## Memory and speed (this container, 4 CPU cores)

| model | peak memory, typical scan | one 10.8k-char function | 100-row dev sample |
|---|---|---|---|
| fp32 PyTorch (current default) | ~4.4 GB | | |
| fp32 ONNX (identical scores) | 2.24 GB | | 97 s |
| w8 ONNX | 1.15 GB | 1.70 GB, 28 s | 129 s |
| dynamic int8 ONNX | 1.15 GB | | 44 s |

A typical scan is the 10-function fixture set. A function long enough to fill a 2,048-token window
still peaks at about 1.7 GB with w8.

## How the benchmark was run

At the user's request the w8 scoring (3.9M tokens) ran on Kaggle CPU sessions instead of this
container: three notebooks `memsafe-w8-bench-{0,1,2}` (version 3, pinned to `a478931`), no GPU.
Each rebuilt the export from the `qwen-ctrl-s42` adapter with the pinned packages (torch 2.15.0,
transformers 5.26.0, onnxruntime 1.29.0, …), checked the input files' sha256 against the committed
manifests, and scored one third of the rows (3.5–6.5 h each at ~80–105 tokens/s).

The exported `model.w8.onnx` files are not byte-identical between builds (sha256 `3ad2e354…` for
shards 0–1, `bdd43346…` for shard 2, `71430a2a…` locally), so the scores were checked before use:
- shard 0, rows 0–199 against the same rows scored locally: max |Δ| 9e-7, 0 of 100 pairs flipped;
- shard 2, 20 rows scored locally: max |Δ| 4e-7.

The byte differences are in serialisation only.

## 1.7B compressed (Dec 12; screening, not a pre-registered test)

The user asked whether a bigger model can be squeezed into the memory budget (ceiling: about 2 GB
for one loaded model). This applies the same w8 scheme to the 1-epoch Qwen3-1.7B run
(`qwen17-s42`, `reports/qwen_size.md`). That model only ties our best 0.6B model, so nothing here
changes the harness default; it measures what a stronger 1.7B would cost to ship.

**How it ran:** three Kaggle CPU notebooks `memsafe-w8-17b-{0,1,2}` (pinned `bcc45ca`, no GPU),
reading the adapter from the private Kaggle dataset `boyatoid/memsafe-qwen17`. Each rebuilt the
export (fp32 ONNX vs PyTorch: max |Δ| 1.2e-7 on 50 valid rows), quantised it and scored 200 of the
first 600 benchmark rows (300 pairs) at ~30 tokens/s (49–121 min). All three built byte-identical
files (`model.w8.onnx` `8e687af8…`, `model.w8.onnx.data` `3c92d285…`). The 1.7B graph is over
protobuf's 2 GB limit, so its weights are saved as external data (`export_onnx.py`, `bcc45ca`).

**Score drift, first 600 benchmark rows** (against each model's own full-precision GPU scores):

| | max abs. change | median | 95th pct | pairs that swap order | Spearman | pair acc. fp → w8 |
|---|---|---|---|---|---|---|
| 1.7B w8 | 0.0152 | 0.00016 | 0.0029 | 8 / 300 | 0.9995 | 0.560 → 0.567 |
| 0.6B w8 (for comparison) | 0.0103 | 0.00002 | 0.0015 | 9 / 300 | 0.9994 | 0.523 → 0.520 |

Every swapped 1.7B pair was a near-tie (stored scores ≤ 0.00016 apart). So on this sample w8
costs the 1.7B about what it costs the 0.6B; the 0.6B's half-point loss only showed on the full
benchmark, and a 1.7B worth shipping would need the same full test.

**Memory and speed** (this container, 4 cores, the same child-process `getrusage` method, fresh
score cache each run):

| model | file size | peak memory, 10-function fixture scan | peak, one 10.8k-char function | time, that function |
|---|---|---|---|---|
| 0.6B fp32 ONNX (current default) | 2.4 GB | 1.85 GB | 2.68 GB | 35 s |
| 0.6B w8 | 0.77 GB | 1.15 GB | 1.70 GB | 31 s |
| **1.7B w8** | **2.08 GB** | **1.65 GB** | **2.66 GB** | **64 s** |

- The 1.7B at w8 uses less memory than today's default on a typical scan, and about the same on
  a function that fills a 2,048-token window. It fits the ~2 GB ceiling for typical scans; long
  functions exceed it briefly, as the current default already does.
- It is about 2× slower than either 0.6B variant on CPU.
- `tests/mcp_roundtrip.py` passes with it (buggy above fixed in 5 of 5 fixture pairs).

**What follows:** a compressed 1.7B is a viable ship option on memory, at roughly half the CPU
speed. It only matters if a stronger 1.7B (the planned second epoch) beats `qwen-ctrl-s42` on the
benchmark; then both routes, this one and distillation into 0.6B, get the same test.

## Files

- `reports/scores/qwen-ctrl-s42-w8_secvul.npy`, `reports/scores/qwen-ctrl-s42-int8_secvul.npy`
- `reports/runs/quant/compare_secvul_w8.json`, `compare_secvul.json` (int8), `extra_secvul_w8.json`
- `scripts/export_onnx.py` (`--scheme w8|dynamic`), `score_model.py --onnx`
- The w8 export and the three Kaggle jobs: private HF repo `boyatoid/memsafe-runs`
  (`jobs/export-qwen-ctrl-s42-w8`, `jobs/w8-bench-{0,1,2}`, `jobs/w8-17b-{0,1,2}`).
- `reports/scores/qwen17-s42-w8_secvul600.npy` (first 600 benchmark rows only)
