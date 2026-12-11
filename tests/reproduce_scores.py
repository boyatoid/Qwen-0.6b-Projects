"""Check that hunt scores functions exactly as the benchmark did.

Scores the first N PrimeVul validation functions through hunt's runtime (cache off, LoRA merged)
and compares them with the variant's stored validation scores from training (GPU, Kaggle).

  python3 tests/reproduce_scores.py [--variant enc-bal-ctrl-s42] [--n 60]
Needs tasks/memsafe/data/processed/primevul/valid.jsonl (built by prepare_data.py).
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["HUNT_NO_CACHE"] = "1"
from hunt.runtime import Handle  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variant")
ap.add_argument("--n", type=int, default=60)
ap.add_argument("--tol", type=float, default=1e-3, help="max |difference| allowed (GPU vs CPU float)")
a = ap.parse_args()
h = Handle("memsafe", a.variant, idle_s=0)
with open(os.path.join(ROOT, "tasks/memsafe/data/processed/primevul/valid.jsonl")) as f:
    texts = [json.loads(line)["func"] for _, line in zip(range(a.n), f)]
ref = np.load(os.path.join(ROOT, f"tasks/memsafe/reports/scores/{h.var}_valid.npy"))[:a.n]
got = h.score(texts)
d = np.abs(np.array([got[t][0] for t in texts]) - ref)
print(f"{h.var}: {a.n} functions, max |hunt - stored| = {d.max():.2e} (tolerance {a.tol})")
sys.exit(0 if d.max() <= a.tol else 1)
