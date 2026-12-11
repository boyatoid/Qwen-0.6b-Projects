# TPU backup path (memsafe)

> **Status: shelved (Dec 11).** The hardware probe (`memsafe-tpu-probe`) sat in Kaggle's TPU
> queue for about 7.5 hours without starting, which is too slow for this project. Nothing here was
> ever run on a real TPU, and no result in the repo depends on it. The code is kept, as tested on
> CPU-emulated XLA below, in case TPU queues improve.

**This folder is a backup, not the main path.** Every result so far comes from Kaggle's T4 GPUs
(`../scripts/`, `../notebooks/`). Kaggle also gives 20 TPU-hours a week, so this folder lets
scoring and training continue on a TPU when GPU quota runs out. Nothing here changes the GPU
scripts: the TPU scripts import from them and never edit them.

A TPU-scored or TPU-trained model is not mixed into a comparison with GPU models until the probe
below has passed on real TPU hardware.

## Why a separate code path

PyTorch on a TPU runs through XLA, which compiles one program per input shape. Our GPU code
batches functions of any length, which would make XLA recompile on nearly every batch. The TPU
scripts pad every batch to a few fixed (rows × length) shapes, keep losses on the device, and
avoid reading values back to the host inside the step loop.

| file | what it does |
|---|---|
| `xla_common.py` | fixed-shape buckets, batch planning, padding, compile counter |
| `score_xla.py` | scores a saved run (encoder or Qwen adapter) on any jsonl; same windows and max-pooling as `scripts/score_model.py`; `--procs N` uses N TPU cores |
| `train_xla.py` | the `train_qwen.py` recipe with fixed-shape batches; `--encoder` for the UniXcoder settings; `--seeds 42 43 …` trains one seed per core at once |
| `check_fork.py` | fails if `train_xla.py`'s copied data section drifts from `train_qwen.py` |
| `kaggle_tpu.py` | pushes a notebook to Kaggle with a TPU (status/output reuse `notebooks/kaggle_run.py`) |
| `build_probe.py` | builds `memsafe_tpu_probe.ipynb`, the hardware check below |

## What has been checked (on this machine's CPU, with XLA emulating a device)

- **Scoring:** `score_xla.py` vs the CPU scorer on enc-pv, 300 PrimeVul valid rows, fp32:
  max difference 2.3e-6, 0 of 31 pairs change order. The compile count stays fixed (9) as
  batches grow from 16 to 64.
- **Training:** `train_xla.py --encoder` runs end to end in fp32 and bf16 and writes
  `metrics.json`. Over 24 steps the compile count settles after step 2 and stays fixed until the
  last step, where the learning rate reaching exactly 0 compiles once more. Two fixes got it there:
  gradients are zeroed inside the optimizer program, and the learning rate is a device tensor
  (as a Python float, `1 - lr·wd` rounds to 1.0 late in the schedule and compiled a new program).
- **Qwen (LoRA) training** runs forward, backward and optimizer steps in bf16 on emulated XLA,
  with the compile count settling after step 2. This needed torch_xla's own gradient
  checkpointing and Qwen's plain ("eager") attention, since SDPA refused mixed bf16/fp32 inputs
  under XLA autocast. The emulated run then ran out of this machine's 15 GB of RAM, so a full Qwen
  run has only been checked on GPU so far.
- **The data section** of `train_xla.py` is identical to `train_qwen.py`'s (`check_fork.py`).

Not yet checked: bf16 on real hardware, Qwen on XLA beyond a smoke run, the multi-core paths
(`--procs`, `--seeds`), and speed. The probe covers these.

## The probe (`memsafe_tpu_probe.ipynb`, about 20–40 TPU minutes)

1. Reports the TPU type, core count and library versions.
2. Re-scores 600 PrimeVul valid rows with enc-pv and qwen-pv and compares with the stored GPU
   scores.
3. Scores the whole 2,640-pair benchmark with enc-pv on every core, against its stored scores.
4. Trains the encoder recipe for 40 steps (tokens per second, and whether compiles stop
   growing), then the Qwen recipe for 12 steps.
5. Trains two seeds at once, one per core, for 8 steps each.

Pass rules (fixed before it runs): mean |score difference| ≤ 5e-3, pairs change order only where
the stored scores are within 0.01; benchmark length-balanced pair accuracy within 0.005 of the
stored value; the compile count stays the same from training step 10 to step 35.

```bash
python3 tasks/memsafe/tpu/build_probe.py --commit <pushed sha>
```

```bash
python3 tasks/memsafe/tpu/kaggle_tpu.py push --user boyatoid --slug memsafe-tpu-probe \
  --title "memsafe tpu probe" --notebook tasks/memsafe/tpu/memsafe_tpu_probe.ipynb \
  --dataset boyatoid/memsafe-combined-jmps --kernel boyatoid/memsafe-encoder --kernel boyatoid/memsafe-qwen
```

## Running locally without a TPU

Install `torch_xla` matching the torch version in a separate venv, then set `PJRT_DEVICE=CPU`:

```bash
PJRT_DEVICE=CPU python3 tasks/memsafe/tpu/score_xla.py --run <run dir> \
  --data tasks/memsafe/data/processed/primevul/valid.jsonl --limit 300 --pairs-first --dtype fp32 --check --out /tmp/x.npy
```

## Known limits

- bf16 on TPU vs fp16 on the T4 gives slightly different scores; the probe measures how much.
- Padding to fixed shapes costs some wasted compute; extra buckets (`--buckets`) trade compile
  time for less padding.
- Each new shape compiles once (seconds to minutes on a TPU), so the first steps are slow.
