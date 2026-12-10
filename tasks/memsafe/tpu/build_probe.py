#!/usr/bin/env python3
"""Build tpu/memsafe_tpu_probe.ipynb: a short Kaggle TPU probe of the backup path.

No result of this probe is a model result; it only says whether the TPU path is usable:

  1. Environment: TPU type and device count, torch / torch_xla / transformers / peft versions,
     host CPUs and RAM.
  2. Scorer check: score_xla.py on 600 PrimeVul valid rows (all pairs first) with enc-pv and
     qwen-pv, against the scores those runs stored on the GPU.
  3. Throughput: enc-pv on the whole SecVulEval benchmark on every core, against its stored
     benchmark scores (and the same length-balanced pair accuracy).
  4. Training: train_xla.py --encoder, 40 optimizer steps on one core: tokens/s, and whether the
     XLA compile count stops growing; then 12 steps of the Qwen (LoRA) recipe: does it run, how fast.
  5. One run per core: train_xla.py --seeds 42 43, 8 steps each.

Pass, fixed before the probe runs (bf16 on the TPU vs fp16 on the T4):
  scores: mean |diff| <= 5e-3, and a pair changes order only where its stored scores are within
  0.01 of each other; benchmark: length-balanced pair accuracy within 0.005 of the stored one;
  training: the compile count is the same at every logged step from 10 to 35 (the last step,
  where the learning rate reaches exactly 0, compiles once more; seen on emulated XLA).

  python3 tasks/memsafe/tpu/build_probe.py --commit <sha>
"""
import argparse
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


def build(commit):
    cells = [md(f"""
# memsafe: TPU backup-path probe

Checks that the TPU scripts in `tasks/memsafe/tpu/` work on Kaggle's TPU and agree with the GPU
results. Not a model result. Pinned to commit `{commit}`. Settings: **TPU, Internet on**.
Inputs: dataset `memsafe-combined-jmps`, notebook outputs `memsafe-encoder` (enc-pv) and
`memsafe-qwen` (qwen-pv). Pass rules are in `tpu/build_probe.py`.
"""), code(f"""
import os, sys, json, glob, time, subprocess, importlib.util, hashlib
REPO = "https://github.com/boyatoid/Qwen-0.6b-Projects"
BRANCH = "Sec-Suite"
COMMIT = {commit!r}
SRC = "/tmp/repo"
OUT = "/kaggle/working/outputs"
os.makedirs(OUT, exist_ok=True)
os.environ["PJRT_DEVICE"] = "TPU"
RESULT = {{}}

def sh(cmd, check=True, timeout=None):
    print("$", cmd, flush=True)
    try:
        p = subprocess.run(cmd, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        print((e.stdout or "")[-20000:] if isinstance(e.stdout, str) else "", flush=True)
        print(f"TIMEOUT after {{timeout}} s", flush=True)
        return None
    print(p.stdout[-20000:], flush=True)
    if check and p.returncode:
        raise SystemExit(f"command failed ({{p.returncode}}): {{cmd}}")
    return p

def save():
    json.dump(RESULT, open(f"{{OUT}}/probe_result.json", "w"), indent=1, default=str)
"""), md("## 1. Environment"), code("""
sh("nproc; free -g | head -2; df -h /kaggle/working | tail -1; python3 --version")
if importlib.util.find_spec("torch_xla") is None:
    import torch
    v = torch.__version__.split("+")[0]
    sh(f"{sys.executable} -m pip install -q 'torch_xla[tpu]=={v}' "
       "-f https://storage.googleapis.com/libtpu-releases/index.html", check=False)
sh(f"{sys.executable} -m pip install -q 'transformers>=4.56' 'peft>=0.17' accelerate scikit-learn", check=False)
sh(f"{sys.executable} -m pip list 2>/dev/null | grep -iE '^(torch|torch.xla|libtpu|jax|transformers|peft|accelerate) ' || true")
env = subprocess.run([sys.executable, "-c", '''
import json, torch, torch_xla, transformers, peft
import torch_xla.runtime as xr
import torch_xla.core.xla_model as xm
d = torch_xla.device()
print(json.dumps({"torch": torch.__version__, "torch_xla": torch_xla.__version__,
                  "transformers": transformers.__version__, "peft": peft.__version__,
                  "devices": xr.global_runtime_device_count(), "hw": xm.xla_device_hw(d),
                  "device_kind": str(getattr(xr, "device_attributes", lambda *_: {})(str(d)))}))
'''], capture_output=True, text=True)
print(env.stdout[-3000:], env.stderr[-3000:])
RESULT["env"] = json.loads(env.stdout.strip().splitlines()[-1]) if env.returncode == 0 else {"error": env.stderr[-2000:]}
RESULT["env"]["nproc"] = os.cpu_count()
NDEV = RESULT["env"].get("devices", 1)
save(); print(json.dumps(RESULT["env"], indent=1))
"""), code("""
if not os.path.isdir(SRC):
    sh(f"git clone -q --branch {BRANCH} {REPO} {SRC}")
sh(f"git -C {SRC} checkout -q {COMMIT} && git -C {SRC} log --oneline -1")
os.chdir(SRC)
T, S = "tasks/memsafe/tpu", "tasks/memsafe/scripts"
PROC = "tasks/memsafe/data/processed"

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()

# data from the attached dataset, each file checked against the committed manifests
man = json.load(open(f"{PROC}/MANIFEST.json"))["files"]
need = {f"primevul/{s}.jsonl": man[f"primevul/{s}.jsonl"]["sha256"] for s in ("train", "valid", "test")}
need["secvul/pairs.jsonl"] = json.load(open("tasks/memsafe/reports/secvul_bench.json"))["pairs_jsonl_sha256"]
for rel, want in need.items():
    hit = sorted(glob.glob(f"/kaggle/input/**/{rel}", recursive=True))
    assert hit, f"{rel} not attached (memsafe-combined-jmps)"
    os.makedirs(os.path.dirname(f"{PROC}/{rel}"), exist_ok=True)
    sh(f"cp {hit[0]} {PROC}/{rel}")
    got = sha256(f"{PROC}/{rel}")
    assert got == want, f"{rel}: sha256 {got} != committed {want}"
    print(f"{rel}: sha256 matches the committed manifest")
RUN = {}
for r in ("enc-pv", "qwen-pv"):
    hit = sorted(glob.glob(f"/kaggle/input/**/outputs/{r}/metrics.json", recursive=True))
    assert hit, f"run {r} not attached"
    RUN[r] = os.path.dirname(hit[0])
print(RUN)
"""), md("## 2. Scorer check against the stored GPU scores (600 valid rows each)"), code("""
import numpy as np
sys.path.insert(0, S)
import metrics as M
rows = [json.loads(l) for l in open(f"{PROC}/primevul/valid.jsonl")]

def compare(name, s, ref, sub):
    d = np.abs(s - ref)
    pr = M.pairs_of(sub)
    flips = [(i, j) for i, j in pr if (s[i] > s[j]) != (ref[i] > ref[j])]
    near = [abs(ref[i] - ref[j]) < 0.01 for i, j in flips]
    out = {"rows": len(sub), "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
           "pairs": len(pr), "pair_flips": len(flips), "flips_not_near_ties": int(len(flips) - sum(near))}
    out["pass"] = out["mean_abs_diff"] <= 5e-3 and out["flips_not_near_ties"] == 0
    print(name, json.dumps(out))
    return out

RESULT["score_check"] = {}
for r, et in (("enc-pv", 32768), ("qwen-pv", 16384)):
    t0 = time.time()
    p = sh(f"python3 {T}/score_xla.py --run {RUN[r]} --data {PROC}/primevul/valid.jsonl --limit 600 "
           f"--pairs-first --eval-tokens {et} --out {OUT}/check_{r}.npy", check=False, timeout=2400)
    if p is None or p.returncode:
        RESULT["score_check"][r] = {"error": "failed or timed out"}; save(); continue
    s, idx = np.load(f"{OUT}/check_{r}.npy"), np.load(f"{OUT}/check_{r}_idx.npy")
    ref = np.load(f"tasks/memsafe/reports/scores/{r}_valid.npy").astype(float)[idx]
    RESULT["score_check"][r] = {**compare(r, s, ref, [rows[i] for i in idx]),
                                "minutes": round((time.time() - t0) / 60, 1),
                                "log_tail": p.stdout.strip().splitlines()[-3:]}
    save()
"""), md("## 3. Throughput: enc-pv on the whole benchmark, every core"), code("""
t0 = time.time()
B = f"{PROC}/secvul/pairs.jsonl"
p = sh(f"python3 {T}/score_xla.py --run {RUN['enc-pv']} --data {B} --eval-tokens 32768 --procs {NDEV} "
       f"--out {OUT}/enc-pv_secvul_tpu.npy", check=False, timeout=2400)
if p is None or p.returncode:
    RESULT["benchmark"] = {"error": "failed or timed out"}
else:
    rows_b = [json.loads(l) for l in open(B)]
    s, ref = np.load(f"{OUT}/enc-pv_secvul_tpu.npy"), np.load("tasks/memsafe/reports/scores/enc-pv_secvul.npy")
    pairs = M.pairs_of(rows_b); g = M.len_groups(rows_b, pairs)
    bt, br = M.pair_len_balanced(s, pairs, g)[0], M.pair_len_balanced(ref, pairs, g)[0]
    RESULT["benchmark"] = {**compare("enc-pv benchmark", s, ref, rows_b), "minutes": round((time.time() - t0) / 60, 1),
                           "balanced_tpu": bt, "balanced_stored": br, "balanced_pass": abs(bt - br) <= 0.005,
                           "procs": NDEV, "log_tail": p.stdout.strip().splitlines()[-4:]}
save(); print(json.dumps(RESULT.get("benchmark"), indent=1, default=str))
"""), md("## 4. Training: 40 steps of the encoder recipe on one core"), code("""
import re
t0 = time.time()
p = sh(f"python3 {T}/train_xla.py --encoder --train primevul --epochs 1 --select balanced --max-steps 40 "
       f"--eval-limit 600 --no-boot --no-save-adapter --log-steps 5 --tag tpu-train-probe --out {OUT}",
       check=False, timeout=3000)
log = p.stdout if p is not None else ""
steps = [(int(a), float(b.replace(",", "")), int(c)) for a, b, c in
         re.findall(r"step (\\d+)/\\d+ .*? ([\\d,]+) tok/s, XLA compiles (\\d+)", log)]
RESULT["train"] = {"rc": None if p is None else p.returncode, "minutes": round((time.time() - t0) / 60, 1),
                   "steps": steps, "log_tail": log.strip().splitlines()[-6:]}
if len(steps) >= 2:
    late = [c for s_, _, c in steps if 10 <= s_ < 40]   # step 40's lr reaches exactly 0: one compile
    RESULT["train"]["compiles_stop_growing"] = len(set(late)) == 1
    RESULT["train"]["tok_per_s_last"] = steps[-1][1]
save(); print(json.dumps(RESULT["train"], indent=1, default=str))
"""), md("## 4b. Training: 12 steps of the Qwen recipe on one core"), code("""
t0 = time.time()
p = sh(f"python3 {T}/train_xla.py --train primevul --epochs 1 --select balanced --max-steps 12 "
       f"--eval-limit 200 --no-boot --no-save-adapter --log-steps 2 --tag tpu-qwen-probe --out {OUT}",
       check=False, timeout=3000)
log = p.stdout if p is not None else ""
steps = [(int(a), float(b.replace(",", "")), int(c)) for a, b, c in
         re.findall(r"step (\\d+)/\\d+ .*? ([\\d,]+) tok/s, XLA compiles (\\d+)", log)]
RESULT["train_qwen"] = {"rc": None if p is None else p.returncode, "minutes": round((time.time() - t0) / 60, 1),
                        "steps": steps, "log_tail": log.strip().splitlines()[-6:]}
save(); print(json.dumps(RESULT["train_qwen"], indent=1, default=str))
"""), md("## 5. One run per core: two seeds at once"), code("""
t0 = time.time()
p = sh(f"python3 {T}/train_xla.py --encoder --train primevul --epochs 1 --select balanced --max-steps 8 "
       f"--eval-limit 200 --no-boot --no-save-adapter --seeds 42 43 --tag tpu-seeds-probe --out {OUT}",
       check=False, timeout=2400)
done = sorted(glob.glob(f"{OUT}/tpu-seeds-probe-s*/metrics.json"))
RESULT["multi_seed"] = {"rc": None if p is None else p.returncode, "finished": [os.path.basename(os.path.dirname(d)) for d in done],
                        "minutes": round((time.time() - t0) / 60, 1)}
save(); print(json.dumps(RESULT, indent=1, default=str)[:6000])
""")]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}, "accelerator": "TPU"},
            "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--commit", default=None, help="pin the repo commit (default: current HEAD)")
    a = ap.parse_args()
    commit = a.commit or subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"],
                                        capture_output=True, text=True).stdout.strip()
    with open(os.path.join(HERE, "memsafe_tpu_probe.ipynb"), "w") as f:
        json.dump(build(commit), f, indent=1)
        f.write("\n")
    print(f"wrote memsafe_tpu_probe.ipynb (commit {commit[:12]})")


if __name__ == "__main__":
    main()
