#!/usr/bin/env python3
"""Backup scorer for TPUs (PyTorch/XLA): the same scores as scripts/score_model.py, in fixed shapes.

Part of the TPU backup path (see tpu/README.md); the GPU/CPU scripts in ../scripts are untouched.
The model, tokenisation, windows, encoder wrapper and max-pooling all come from
scripts/score_model.py's Scorer; only the batching differs:

  * XLA compiles one program per input shape, so every batch is padded to a fixed (rows, length)
    from a small set of length buckets (default 128, 256, 512, 1024 and the run's max_len), with
    rows = eval_tokens // length. Extra padding is masked, and short batches are filled with
    copies of a real window whose outputs are dropped, so the scores do not depend on the padding
    (checked: --check compares with Scorer on the CPU).
  * Outputs are fetched from the device every --fetch-every batches, not after each one.
  * --procs N splits the batches over N TPU cores (one process per core, torch_xla.launch); each
    writes its share, and the parent max-pools them.

On a TPU the model runs in bfloat16 (--dtype bf16, the TPU's native type; the GPU scored in fp16
autocast); --dtype fp32 is for the CPU check.

  # local check, XLA emulated on the CPU (PJRT_DEVICE=CPU), fp32, against score_model.py:
  python3 tasks/memsafe/tpu/score_xla.py --run <dl>/enc-pv --data valid.jsonl --limit 60 \\
      --pairs-first --dtype fp32 --check --out /tmp/x.npy
  # on a Kaggle TPU VM:
  python3 tasks/memsafe/tpu/score_xla.py --run <dl>/qwen-pv --data pairs.jsonl --procs 8 --out s.npy
"""
import argparse
import json
import os
import sys
import time

import numpy as np

# transformers swaps in "hub kernels" by default, and its kernel library rejects XLA devices
os.environ.setdefault("USE_HUB_KERNELS", "NO")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
from score_model import SAFE, Scorer  # noqa: E402

sys.path.insert(0, HERE)
from xla_common import compile_count, fixed_batch, make_buckets, plan_eval, rows_for  # noqa: E402


def select_rows(rows, limit, pairs_first):
    """The row selection of score_model.py's --limit / --pairs-first."""
    idx = np.arange(len(rows))
    if limit:
        if pairs_first:
            pi = [i for i, r in enumerate(rows) if r.get("pair_id")]
            idx = np.array(pi + [i for i, r in enumerate(rows) if not r.get("pair_id")])
        idx = np.sort(idx[:limit])
    return idx


class XlaScorer(Scorer):
    """Scorer on an XLA device, with fixed batch shapes."""

    def __init__(self, run, eval_tokens=16384, dtype="bf16", buckets=(128, 256, 512, 1024), threads=4):
        import torch
        import torch_xla
        super().__init__(run, threads=threads, eval_tokens=eval_tokens, device="cpu")
        self.xla = torch_xla
        self.dev = torch_xla.device()
        if dtype == "bf16":
            self.model.to(torch.bfloat16)
        self.model.to(self.dev)
        self.buckets = make_buckets(buckets, self.max_len)

    def plan(self, rows):
        """Deterministic list of batches: (bucket length, [(row, window ids)]), same in every process."""
        wins = []
        for i0 in range(0, len(rows), 2000):
            ch = rows[i0:i0 + 2000]
            for j, ids in enumerate(self.encode([r["func"] for r in ch])):
                wins += [(i0 + j, w) for _, w in self.windows(ids)]
        return plan_eval(wins, self.buckets, len(self.pre) + len(self.post), self.eval_tokens)

    def fixed_batch(self, L, ws):
        x, m = fixed_batch(self.torch, [w for _, w in ws], L, rows_for(L, self.eval_tokens),
                           self.tok.pad_token_id, self.pre, self.post)
        return x.to(self.dev), m.to(self.dev)

    def score_batches(self, n_rows, batches, fetch_every=32, what="", log_every=60):
        """P(vulnerable) per row over the given batches (rows not in them stay -1)."""
        torch = self.torch
        pv = np.full(n_rows, -1.0)
        pending = []
        tot = sum(len(w) for _, ws in batches for _, w in ws) or 1
        done, t0, last = 0, time.time(), time.time()

        def flush():
            for ws, p in pending:
                pr = p.cpu().float().numpy()  # transfer runs the queued graphs
                for (ri, _), q in zip(ws, pr):
                    pv[ri] = max(pv[ri], 1.0 - q[SAFE])
            pending.clear()

        with torch.no_grad():
            for b, (L, ws) in enumerate(batches):
                x, m = self.fixed_batch(L, ws)
                lg = self.model(input_ids=x, attention_mask=m).logits
                pending.append((ws, torch.softmax(lg.float(), -1)))
                self.xla.sync()
                done += sum(len(w) for _, w in ws)
                if len(pending) >= fetch_every:
                    flush()
                if time.time() - last > log_every:
                    el = time.time() - t0
                    print(f"  scoring {what}: {done / tot:.0%} ({done / el:,.0f} tok/s, "
                          f"ETA {el * (tot - done) / max(1, done) / 60:.1f} min)", flush=True)
                    last = time.time()
            flush()
        return pv


def work(index, a, sub, out_part):
    """One process: its share of the batches (every procs-th one), saved to out_part(index)."""
    sc = XlaScorer(a.run, a.eval_tokens, a.dtype, tuple(a.buckets), a.threads)
    batches = sc.plan(sub)
    mine = batches[index::a.procs]
    t0 = time.time()
    pv = sc.score_batches(len(sub), mine, a.fetch_every,
                          what=f"{os.path.basename(a.run.rstrip('/'))} [{index + 1}/{a.procs}]")
    np.save(out_part(index), pv)
    lens = sorted({L for L, _ in batches})
    print(f"  process {index}: {len(mine)}/{len(batches)} batches in {(time.time() - t0) / 60:.1f} min, "
          f"buckets used {lens}, XLA compiles {compile_count()}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--pairs-first", action="store_true")
    ap.add_argument("--eval-tokens", type=int, default=16384, help="tokens per batch (rows = this // length)")
    ap.add_argument("--buckets", type=int, nargs="+", default=[128, 256, 512, 1024],
                    help="padded lengths; the run's max_len is always added")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--procs", type=int, default=1, help="TPU cores to use (one process each)")
    ap.add_argument("--fetch-every", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4, help="host threads (model loading, CPU emulation)")
    ap.add_argument("--check", action="store_true",
                    help="also score on the CPU with score_model.Scorer and report the difference")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    with open(a.data, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    idx = select_rows(rows, a.limit, a.pairs_first)
    sub = [rows[i] for i in idx]
    stem = a.out[:-4] if a.out.endswith(".npy") else a.out
    out_part = lambda k: f"{stem}.proc{k}.npy"
    t0 = time.time()
    if a.procs == 1:
        work(0, a, sub, out_part)
    else:
        import torch_xla
        torch_xla.launch(work, args=(a, sub, out_part))
    parts = [np.load(out_part(k)) for k in range(a.procs)]
    s = np.max(np.stack(parts), axis=0)
    assert len(s) == len(sub) and (s >= 0).all(), "missing or unscored rows"
    np.save(a.out, s.astype(np.float32))
    for k in range(a.procs):
        os.remove(out_part(k))
    if a.limit:
        np.save(a.out.replace(".npy", "_idx.npy"), idx)
    print(f"scored {len(idx)} rows in {(time.time() - t0) / 60:.1f} min -> {a.out}", flush=True)

    if a.check:
        ref = Scorer(a.run, a.threads, 8192, "cpu").score(sub, what="CPU reference")
        d = np.abs(s - ref)
        from metrics import pairs_of
        pr = pairs_of(sub)  # (vulnerable, patched) row pairs, as metrics.py forms them
        flips = sum((s[i] > s[j]) != (ref[i] > ref[j]) for i, j in pr)
        print(json.dumps({"rows": len(sub), "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                          "pairs": len(pr), "pair_order_flips": int(flips)}), flush=True)


if __name__ == "__main__":
    main()
