#!/usr/bin/env python3
"""Print a tiny, pasteable summary of a training run -- no file download needed.

The full outputs/ directory is ~50 MB (mostly the LoRA adapter). Comparing two
models statistically needs only the per-example test scores, which are a few KB.
This prints them as base64 so they can be pasted into a chat or an issue, plus
the error indices, which are all McNemar needs.

Usage
  python3 scripts/export_run_summary.py                       # outputs/qwen-clean
  python3 scripts/export_run_summary.py --run outputs/qwen-dirty-control
Decode with
  python3 scripts/export_run_summary.py --decode <base64> --out scores.npy
"""
import argparse
import base64
import json
import zlib
from pathlib import Path

import numpy as np


def encode(scores):
    """float16 is plenty: scores are probabilities and we only threshold them."""
    raw = np.asarray(scores, dtype=np.float16).tobytes()
    return base64.b64encode(zlib.compress(raw, 9)).decode()


def decode(blob):
    raw = zlib.decompress(base64.b64decode(blob))
    return np.frombuffer(raw, dtype=np.float16).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/qwen-clean")
    ap.add_argument("--variant", default="clean")
    ap.add_argument("--decode")
    ap.add_argument("--out")
    g = ap.parse_args()

    if g.decode:
        s = decode(g.decode)
        print(f"decoded {len(s)} scores, range [{s.min():.4f}, {s.max():.4f}]")
        if g.out:
            np.save(g.out, s)
            print("wrote", g.out)
        return

    run = Path(g.run)
    m = json.loads((run / "metrics.json").read_text())
    s = np.load(run / "test_scores.npy")
    thr = m["op_val_best_f1"]["threshold"]

    lab_path = Path("data/processed") / g.variant / "test.jsonl"
    y = np.array([json.loads(l)["label_id"] for l in lab_path.open(encoding="utf-8")])
    if len(y) != len(s):
        raise SystemExit(f"length mismatch: {len(y)} labels vs {len(s)} scores "
                         f"-- is --variant right?")

    pred = (s >= thr).astype(int)
    err = np.where(pred != y)[0]
    fn = np.where((pred == 0) & (y == 1))[0]
    fp = np.where((pred == 1) & (y == 0))[0]
    o = m["op_val_best_f1"]

    print("=" * 66)
    print(f"run        {run.name}   variant={m['variant']}")
    print(f"threshold  {thr}")
    print(f"F1         {o['f1']}   CI95 {o['ci95'].get('f1')}")
    print(f"precision  {o['precision']}   recall {o['recall']}")
    print(f"AUC        {m.get('roc_auc')}   train_min {m.get('train_minutes')}")
    print(f"errors     {len(err)}  (fp={len(fp)} fn={len(fn)})")
    print()
    print(f"ERROR_INDICES   = {err.tolist()}")
    print(f"FALSE_NEGATIVES = {fn.tolist()}")
    print(f"FALSE_POSITIVES = {fp.tolist()}")
    print()
    print("TEST_SCORES_B64 (paste this; decode with --decode):")
    print(encode(s))
    print("=" * 66)


if __name__ == "__main__":
    main()
