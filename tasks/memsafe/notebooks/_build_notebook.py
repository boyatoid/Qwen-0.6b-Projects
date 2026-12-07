#!/usr/bin/env python3
"""Build the memsafe Phase 4 Kaggle notebooks (thin wrappers around the repo scripts).

  memsafe_qwen_probe.ipynb  ~30 min: data build + verify, then two short runs
                            (one per GPU) to measure tokens/s and peak memory
                            at 16k and 32k tokens per micro-batch. Not a result.
  memsafe_qwen.ipynb        the Phase 4 runs: PrimeVul, + Juliet clean, + Juliet
                            shortcut (control), spread over the available GPUs,
                            then paired comparisons against the baselines.

Every notebook rebuilds the data from the sources and refuses to train unless
verify_splits.py confirms it is byte-identical to the committed MANIFEST.json.
The code is pinned to COMMIT so a notebook run is reproducible from the repo.

Usage
  python3 tasks/memsafe/notebooks/_build_notebook.py [--commit <sha>]
Then either upload the .ipynb to Kaggle (Accelerator: GPU T4 x2, Internet: on,
Save & Run All) or push it with tasks/memsafe/notebooks/kaggle_run.py.
"""
import argparse
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


RUNS = {
    "probe": [
        # with the padding mask (probe 1) 8k ran at ~1.1k tok/s, peak 7.8 GiB, and 16k OOM'd in
        # SDPA's math kernel; mask-free attention should be faster and leaner, so probe 16k vs 32k
        ("probe-16k", "--train primevul+juliet --epochs 1 --max-steps 25 --eval-limit 600 --no-boot "
                      "--no-save-adapter --tokens-per-batch 16384 --eval-tokens-per-batch 32768"),
        ("probe-32k", "--train primevul+juliet --epochs 1 --max-steps 25 --eval-limit 600 --no-boot "
                      "--no-save-adapter --tokens-per-batch 32768 --eval-tokens-per-batch 65536"),
    ],
    "full": [
        ("qwen-pv", "--train primevul"),
        ("qwen-pv-juliet", "--train primevul+juliet --juliet-variant clean"),
        ("qwen-pv-juliet-shortcut", "--train primevul+juliet --juliet-variant shortcut"),
    ],
}
# paired comparisons run after the full notebook: (A, B) -> "does B beat A?"
COMPARISONS = [("tfidf", "qwen-pv"), ("length", "qwen-pv"), ("tfidf", "qwen-pv-juliet"),
               ("qwen-pv", "qwen-pv-juliet"), ("qwen-pv-juliet", "qwen-pv-juliet-shortcut")]


def build(mode, commit, extra_args, juliet=True):
    runs = [(t, a + (" " + extra_args if extra_args else "")) for t, a in RUNS[mode]]
    if not juliet:  # PrimeVul-only build: no NIST download
        runs = [(t, a.replace("--train primevul+juliet", "--train primevul")) for t, a in runs
                if mode == "probe" or "juliet" not in t]
    cells = [md(f"""
# memsafe Phase 4: Qwen3-0.6B memory-bug classifier ({mode})

Thin wrapper around `tasks/memsafe/scripts/` on the `Sec-Suite` branch of
[boyatoid/Qwen-0.6b-Projects](https://github.com/boyatoid/Qwen-0.6b-Projects), pinned to
commit `{commit or 'branch head'}`. Kaggle settings: **Accelerator GPU T4 x2, Internet on**, then
*Save & Run All*. Everything this run produces is under `/kaggle/working/outputs`.

{"**Probe run**: measures throughput and memory on two short runs. Its metrics use a subset of valid/test and are **not** results." if mode == "probe" else "Runs: " + ", ".join(f"`{t}`" for t, _ in runs) + ". The bar is in `reports/baselines.md`: pair-accuracy CI above 0.5, and beat TF-IDF (AUC 0.838, AP 0.131) in a paired bootstrap."}
"""),
             code(f"""
MODE = {mode!r}
REPO = "https://github.com/boyatoid/Qwen-0.6b-Projects"
BRANCH = "Sec-Suite"
COMMIT = {commit!r}          # "" = branch head
JULIET = {juliet!r}           # False: PrimeVul only (skips the NIST Juliet download)
SRC = "/tmp/repo"             # code + data stay out of /kaggle/working (which is saved)
RAW = "/tmp/memsafe-raw"
OUT = "/kaggle/working/outputs"
RUNS = {runs!r}
COMPARISONS = {[c for c in COMPARISONS if juliet or "juliet" not in c[0] + c[1]] if mode == "full" else []!r}
"""),
             code("""
import os, subprocess, sys, time, json, glob
import torch

def sh(cmd, check=True):
    print("$", cmd, flush=True)
    p = subprocess.run(cmd, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(p.stdout[-20000:], flush=True)
    if check and p.returncode:
        raise SystemExit(f"command failed ({p.returncode}): {cmd}")
    return p

print(sys.version)
print("torch", torch.__version__, "cuda", torch.version.cuda)
NGPU = torch.cuda.device_count()
for i in range(NGPU):
    print(f"GPU{i}:", torch.cuda.get_device_name(i), torch.cuda.get_device_properties(i).total_memory // 2**20, "MiB")
assert NGPU >= 1, "No GPU: Settings -> Accelerator -> GPU T4 x2"
sh("nproc; free -g | head -2; df -h /tmp /kaggle/working | tail -2")
"""),
             code("""
# tree-sitter versions are pinned: Juliet function extraction must match MANIFEST.json byte for byte
sh(f"{sys.executable} -m pip install -q 'transformers>=4.56' 'peft>=0.17' accelerate "
   "tree-sitter==0.27.0 tree-sitter-c==0.24.2 tree-sitter-cpp==0.23.4 tokenizers")
# Kaggle's image ships torchao 0.10; peft >= 0.21 raises ImportError on an old torchao instead
# of skipping it (this stopped a probe). Nothing here uses torchao.
sh(f"{sys.executable} -m pip uninstall -y -q torchao || true")
sh(f"{sys.executable} -m pip list 2>/dev/null | grep -iE '^(torch|transformers|peft|accelerate|tree.sitter|tokenizers|pandas|pyarrow|scikit-learn|torchao) ' || true")
# preflight, a few seconds: the same LoRA wrap train_qwen.py does, on a tiny random Qwen3, so a
# library clash fails here and not after the data build
sh(f'''{sys.executable} -c "
from transformers import Qwen3Config, AutoModelForSequenceClassification
from peft import LoraConfig, TaskType, get_peft_model
import torch
c = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_labels=6, pad_token_id=0)
m = get_peft_model(AutoModelForSequenceClassification.from_config(c), LoraConfig(task_type=TaskType.SEQ_CLS,
    r=4, lora_alpha=8, target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
    modules_to_save=['score']))
print('preflight ok: logits', tuple(m(input_ids=torch.ones(2, 8, dtype=torch.long)).logits.shape))
"''')
"""),
             code("""
if not os.path.isdir(SRC):
    sh(f"git clone -q --branch {BRANCH} {REPO} {SRC}")
if COMMIT:
    sh(f"git -C {SRC} checkout -q {COMMIT}")
sh(f"git -C {SRC} log --oneline -1")
os.chdir(SRC)
S = "tasks/memsafe/scripts"
"""),
             md("## Data: rebuild from the sources, then prove it is the committed data"),
             code("""
t0 = time.time()
if JULIET:
    sh(f"python3 {S}/prepare_data.py --raw {RAW} --download --workers {os.cpu_count()}")
    # prepare_data rewrites MANIFEST.json: it must come out identical to the committed one
    sh("git diff --exit-code --stat -- tasks/memsafe/data/processed/MANIFEST.json")
    sh(f"python3 {S}/verify_splits.py")   # exits 1 (and stops the notebook) on any mismatch
else:
    sh(f"python3 {S}/prepare_data.py --raw {RAW} --download --skip-juliet")
    sh(f"python3 {S}/verify_splits.py --only primevul")   # hashes vs the committed MANIFEST.json
print(f"data ready in {(time.time() - t0) / 60:.1f} min")
"""),
             md("## Training runs (one per GPU at a time; progress lines are streamed below)"),
             code("""
os.makedirs(OUT, exist_ok=True)

def launch(tag, args, gpu):
    log = open(f"{OUT}/{tag}.log", "w")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1",
           "TOKENIZERS_PARALLELISM": "false"}
    cmd = f"python3 {S}/train_qwen.py --tag {tag} --out {OUT} {args}"
    print(f"== GPU{gpu} start {tag}: {cmd}", flush=True)
    return subprocess.Popen(cmd.split(), stdout=log, stderr=subprocess.STDOUT, env=env)

queue, running, seen, rc = list(RUNS), {}, {}, {}
t0 = time.time()
while queue or running:
    for g in range(NGPU):
        if g not in running and queue:
            tag, args = queue.pop(0)
            running[g] = (tag, launch(tag, args, g))
            seen[tag] = 0
    time.sleep(30)
    for g, (tag, p) in list(running.items()):
        lines = open(f"{OUT}/{tag}.log", errors="replace").read().splitlines()
        for l in lines[seen[tag]:]:
            if l.startswith("[") or "Error" in l or "error" in l[:40]:
                print(f"GPU{g} {tag} | {l}", flush=True)
        seen[tag] = len(lines)
        if p.poll() is not None:
            rc[tag] = p.returncode
            print(f"== GPU{g} {tag} finished rc={p.returncode} at {(time.time() - t0) / 60:.0f} min", flush=True)
            if p.returncode:
                print("\\n".join(lines[-60:]), flush=True)
            del running[g]
print("return codes:", rc)
"""),
             md("## Results"),
             code("""
base = json.load(open("tasks/memsafe/reports/baselines.json"))
res = {}
for t, _ in RUNS:
    p = f"{OUT}/{t}/metrics.json"
    if os.path.exists(p):
        res.update(json.load(open(p)))

def fmt(v, ci=None):
    if v is None:
        return "-"
    return f"{v:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")

hdr = "| model | AUC | AP | pair acc | F1@thr | recall@5% | AUC Q1 (shortest) | unseen AUC | type macro-F1 | best ep | train min |"
rows = [hdr, "|" + "---|" * 11]
for name, r in [("tfidf (bar)", base["tfidf"]), ("length", base["length"])] + list(res.items()):
    ci = r.get("ci95", {})
    run = r.get("run", {})
    rows.append(f"| {name} | {fmt(r['auc'], ci.get('auc'))} | {fmt(r['ap'], ci.get('ap'))} | "
                f"{fmt(r['pair_acc'], ci.get('pair_acc'))} | {fmt(r['at_threshold']['f1'])} | "
                f"{fmt(r['recall_at_budget']['5%'])} | {fmt(r['by_length']['Q1']['auc'])} | "
                f"{fmt(r.get('unseen_project', {}).get('auc'))} | {fmt(r.get('type_macro_f1'))} | "
                f"{run.get('best_epoch', '-')} | {run.get('train_minutes', '-')} |")
table = "\\n".join(rows)
print(table)
for t, r in res.items():
    print(t, "history:", r["run"]["history"], "| juliet valid AUC:", r.get("juliet_valid_auc"))
open(f"{OUT}/summary.md", "w").write(table + "\\n")
"""),
             code("""
# paired tests (reports/baselines.md: use the bootstrap deltas, not McNemar)
dirs = " ".join(f"{OUT}/{t}" for t in res)
extra = " ".join(f"{OUT}/{t}/metrics.json" for t in res)
cmp_all = {}
for a, b in COMPARISONS:
    if b in res and (a in res or a in base):
        out = f"{OUT}/compare_{b}_vs_{a}.json"
        sh(f"python3 {S}/compare_models.py --a {a} --b {b} --scores-dir {dirs} --extra-results {extra} --out {out}")
        cmp_all[f"{b} vs {a}"] = json.load(open(out))[0]
json.dump(cmp_all, open(f"{OUT}/comparisons.json", "w"), indent=1)
"""),
             code("""
# throughput / memory lines (the probe's purpose; useful for every run)
for t, _ in RUNS:
    p = f"{OUT}/{t}.log"
    if os.path.exists(p):
        ls = [l for l in open(p, errors="replace").read().splitlines() if "tok/s" in l]
        print(t, *ls[-3:], sep="\\n  ")
sh(f"du -sh {OUT}/* | sort -h | tail -20")
print("total wall time so far: see run logs; outputs in", OUT)
"""),
             ]
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", default=None, help="pin the repo commit (default: current HEAD)")
    ap.add_argument("--extra-args", default="", help="appended to every train_qwen.py call")
    ap.add_argument("--no-juliet", action="store_true",
                    help="PrimeVul-only notebooks (no NIST download; Juliet runs dropped)")
    a = ap.parse_args()
    commit = a.commit if a.commit is not None else subprocess.run(
        ["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    for mode, name in (("probe", "memsafe_qwen_probe.ipynb"), ("full", "memsafe_qwen.ipynb")):
        with open(os.path.join(HERE, name), "w") as f:
            json.dump(build(mode, commit, a.extra_args, juliet=not a.no_juliet), f, indent=1)
            f.write("\n")
        print(f"wrote {name} (commit {commit[:12] or 'branch head'}, juliet={not a.no_juliet})")


if __name__ == "__main__":
    main()
