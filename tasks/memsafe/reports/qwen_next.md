# Qwen3-0.6B: cleaned training labels, and 4k-token windows (Dec 12)

**Questions** (PLAN.md, "Next Qwen runs", written before training). Each run is
`qwen-ctrl-s42`'s recipe (PrimeVul, 2 epochs, LoRA r32/α64, `--select balanced`, seed 42) with
exactly one change, compared with `qwen-ctrl-s42`'s committed benchmark scores. One seed each.

| run | the one change |
|---|---|
| `qwen-clean-s42` | drop the 435 PrimeVul training pairs GLM 5.3 did not confirm (`--verified-pairs reports/runs/verify/primevul-train-v1.jsonl`): 1,446 of 1,881 pairs kept; unpaired rows unchanged |
| `qwen-long4k-s42` | 4,096-token windows, stride 3,584 (was 2,048 / 1,792), so most functions are read whole |

**Job.** Kaggle `memsafe-qwen-next` v1 (notebook `memsafe_qwen_next.ipynb`, pinned to
`de1aa4e`), 4 h 58 min on 2 GPUs. Data checks passed. Both trainings ended `rc=0`.
`qwen-long4k-s42`'s benchmark scoring ran out of GPU memory: the job scored it with a
16k-token batch, which is four 4,096-token windows at once. Its PrimeVul valid and test scores
were written by the trainer and are complete. A scoring-only notebook
(`memsafe_score_qwen_long4k.ipynb`, one window per batch) is built and waits for a GPU
go-ahead; on CPU it reproduces the stored validation scores to 5e-4 on 6 rows.

## Cleaned labels: pre-registered result

Benchmark Δ length-balanced pair accuracy, `qwen-clean-s42` − `qwen-ctrl-s42`:

| set | qwen-ctrl-s42 | qwen-clean-s42 | Δ [95% CI] |
|---|---|---|---|
| **full benchmark (2,640 pairs)** | 0.621 [0.598, 0.643] | 0.577 [0.555, 0.600] | **−0.044 [−0.069, −0.017]** |
| confirmed pairs (1,159, secondary) | 0.653 | 0.602 | −0.052 [−0.099, −0.006] |
| full benchmark, AUC | | | −0.008 [−0.015, −0.002] |
| full benchmark, raw pair accuracy | 0.648 | 0.586 | −0.062 [−0.082, −0.041] |

**Verdict: cleaned labels don't help; this run is clearly worse.** The drop is also there on the
confirmed benchmark pairs, where label noise in the benchmark can't explain it.

**Reported only:**
- PrimeVul test: Δ balanced −0.113 [−0.200, −0.038], ΔAUC −0.002 (not resolved).
- PrimeVul validation (selection set): kept epoch 2, val balanced 0.608 against
  `qwen-ctrl-s42`'s 0.662. So the gap was visible before test.
- Training time 88 min per epoch (109 for the control): 23% fewer pairs.

**Possible reasons** (not tested):
- Fewer pairs means less of the pair loss, which is the part of training that teaches
  buggy-vs-fixed. 435 fewer pairs may cost more than the noise they carry.
- GLM's "no" often meant "the memory bug isn't inside this function". Those pairs still differ
  by a real fix, and may still teach useful contrasts.
- One seed. The two earlier 0.6B runs with the same recipe (`qwen-pv`, `qwen-ctrl-s42`) differed
  by 0.020, so −0.044 is larger than the noise we've seen, but not by much.

**What follows:** dropping pairs is the wrong way to use the GLM verdicts. If labels are used
again, it should be as weights or as an extra signal, not as a filter. The PrimeVul + MegaVul
confirmed-pairs run (3,456 pairs), which was waiting on this result, is not worth running as
planned: it filters the same way.

## 4k windows: pending

The pre-registered test needs the benchmark scores. Reported only, from the trainer's own
scores:

| | qwen-ctrl-s42 | qwen-long4k-s42 |
|---|---|---|
| PrimeVul valid, balanced (kept epoch 2) | 0.662 | 0.672 |
| PrimeVul test, Δ balanced vs ctrl | | −0.044 [−0.135, +0.042] |
| PrimeVul test, ΔAUC / ΔAP vs ctrl | | −0.007 (not resolved) / −0.009 [−0.018, −0.001] |
| train time per epoch | 109 min | 124 min |
