#!/usr/bin/env python3
"""Fail if train_xla.py's copied data block has drifted from scripts/train_qwen.py.

train_xla.py copies the sampling block of train_qwen.main() verbatim (from the "# ---- data"
marker to the "# ---- model" marker) so that a TPU run draws the same training units as a GPU
run. Run this after any change to train_qwen.py; on a mismatch, re-copy the block.

  python3 tasks/memsafe/tpu/check_fork.py
"""
import difflib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def block(path):
    src = open(path, encoding="utf-8").read().splitlines(keepends=True)
    i = next(k for k, l in enumerate(src) if l.startswith("    # ----") and l.rstrip().endswith("data"))
    j = next(k for k, l in enumerate(src) if l.startswith("    # ----") and l.rstrip().endswith("model"))
    return src[i + 1:j]  # the marker lines themselves differ in length; the code between must not


def main():
    gpu = block(os.path.join(HERE, "..", "scripts", "train_qwen.py"))
    tpu = block(os.path.join(HERE, "train_xla.py"))
    if gpu == tpu:
        print(f"ok: train_xla.py's data block matches train_qwen.py ({len(gpu)} lines)")
        return
    sys.stdout.writelines(difflib.unified_diff(gpu, tpu, "scripts/train_qwen.py", "tpu/train_xla.py"))
    sys.exit("train_xla.py's data block differs from train_qwen.py: re-copy it")


if __name__ == "__main__":
    main()
