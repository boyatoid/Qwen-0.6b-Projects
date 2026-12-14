#!/usr/bin/env python3
"""Build the memsafe Phase 4 Kaggle notebooks (thin wrappers around the repo scripts).

  memsafe_qwen_probe.ipynb  ~30 min: data build + verify, then two short runs
                            (one per GPU) to measure tokens/s and peak memory
                            at 16k and 32k tokens per micro-batch. Not a result.
  memsafe_qwen.ipynb        the Phase 4 runs: PrimeVul, + Juliet clean, + Juliet
                            shortcut (control), spread over the available GPUs,
                            then paired comparisons against the baselines.

  memsafe_encoder.ipynb     the encoder tier: enc-pv and enc-pv-juliet with train_encoder.py
                            (UniXcoder 125M, same loop and metrics), one per GPU.
  memsafe_data_raw.ipynb        CPU only. Output = the private Kaggle dataset memsafe-raw
  memsafe_data_processed.ipynb  (raw sources) and memsafe-processed (the built splits).
  memsafe_data_combined.ipynb   CPU only. Processed splits + SecVulEval benchmark + MegaVul
                                training data, each checked against its committed manifest;
                                training notebooks attach its output with --kernel.
  memsafe_encoder_mutation.ipynb UniXcoder: synthetic bug pairs (mutate_c.py) short first, then
                            PrimeVul; mutations only; PrimeVul + 1-function-commit MegaVul (2 seeds each),
  memsafe_encoder_megavul.ipynb UniXcoder + MegaVul pairs, and a half-data point (2 seeds each),
                                then the pooled test on the SecVulEval benchmark.

Training notebooks take their data from an attached memsafe-processed dataset, else build it
from an attached memsafe-raw, else from downloads. Every path ends in verify_splits.py: no
training unless the data is byte-identical to the committed MANIFEST.json.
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
    # the encoder tier (train_encoder.py: UniXcoder 125M, full fine-tune, same loop and metrics)
    "encoder": [
        ("enc-pv", "--train primevul"),
        ("enc-pv-juliet", "--train primevul+juliet --juliet-variant clean"),
    ],
    # newer encoders with heavy code pretraining (ModernBERT architecture, 22 layers), trained
    # exactly like enc-pv except the base and lr (5e-5, ModernBERT's fine-tuning range)
    "bases": [
        ("enc-mbert-pv", "--model answerdotai/ModernBERT-base --lr 5e-5 --train primevul"),
        ("enc-ettin-pv", "--model jhu-clsp/ettin-encoder-150m --lr 5e-5 --train primevul"),
    ],
    # training-signal experiments on UniXcoder: enc-pv's settings, the best epoch chosen on
    # validation pair accuracy, plus one change each (all three in enc-sig-all); enc-sig-ctrl
    # is enc-pv with another seed, to show how far a rerun alone moves the numbers
    "signal": [
        ("enc-sig-ctrl", "--train primevul --select pair --seed 43"),
        ("enc-sig-matched", "--train primevul --select pair --neg-sampling matched"),
        ("enc-sig-rename", "--train primevul --select pair --rename-ids 0.5"),
        ("enc-sig-lines", "--train primevul --select pair --line-loss 0.5"),
        ("enc-sig-all", "--train primevul --select pair --neg-sampling matched --rename-ids 0.5 "
                        "--line-loss 0.5"),
    ],
    # mixed negatives (half matched, half random) vs random-negative controls, 2 seeds each;
    # every run keeps the epoch with the best validation LENGTH-BALANCED pair accuracy
    # (reports/signal.md). enc-bal-ctrl-s42 trains exactly like enc-pv; only its kept epoch can differ
    "mixed": [
        ("enc-bal-ctrl-s42", "--train primevul --select balanced --seed 42"),
        ("enc-mix-s42", "--train primevul --select balanced --neg-sampling mixed --seed 42"),
        ("enc-bal-ctrl-s43", "--train primevul --select balanced --seed 43"),
        ("enc-mix-s43", "--train primevul --select balanced --neg-sampling mixed --seed 43"),
    ],
    # more data: PrimeVul + MegaVul pairs (build_megavul_train.py), and a half-data learning-curve
    # point; settings as enc-bal-ctrl-s42/s43 (the controls, already trained and committed)
    "megavul": [
        ("enc-mv-s42", "--train primevul+megavul --select balanced --seed 42"),
        ("enc-mv-s43", "--train primevul+megavul --select balanced --seed 43"),
        ("enc-half-s42", "--train primevul --train-frac 0.5 --select balanced --seed 42"),
        ("enc-half-s43", "--train primevul --train-frac 0.5 --select balanced --seed 43"),
    ],
    # teach bug patterns, not length (PLAN.md): synthetic bug pairs injected into real safe
    # functions (mutate_c.py), short functions first; then the control recipe on PrimeVul from those
    # weights. A run whose args name {OUT}/<run>/model waits for that run (and is skipped if it failed)
    "mutation": [
        ("enc-mut-s42", "--train mutations --short-first 1000 --epochs 2 --neg-ratio 2 --select balanced --seed 42"),
        ("enc-mut-s43", "--train mutations --short-first 1000 --epochs 2 --neg-ratio 2 --select balanced --seed 43"),
        ("enc-mv1-s42", "--train primevul+megavul1 --select balanced --seed 42"),
        ("enc-mut-cur-s42", "--model {OUT}/enc-mut-s42/model --train primevul --select balanced --seed 42"),
        ("enc-mut-cur-s43", "--model {OUT}/enc-mut-s43/model --train primevul --select balanced --seed 43"),
        ("enc-mv1-s43", "--train primevul+megavul1 --select balanced --seed 43"),
    ],
    # Qwen curriculum vs a fresh-LoRA control (PLAN.md, Dec 10): stage 1 on synthetic bugs (short
    # functions only, 1 epoch; its own valid/test scoring is cut to 600 rows, unused), stage 2 on
    # PrimeVul from that adapter. score-* entries run score_model.py once their run has finished.
    "qwen-mutation": [
        ("qwen-mut-s42", "--train mutations --short-first 1000 --epochs 1 --neg-ratio 2 --select balanced "
                         "--seed 42 --eval-limit 600 --no-boot"),
        ("qwen-ctrl-s42", "--train primevul --epochs 2 --select balanced --seed 42"),
        ("qwen-mut-cur-s42", "--init-adapter {OUT}/qwen-mut-s42/adapter --train primevul --epochs 2 "
                             "--select balanced --seed 42"),
        ("score-qwen-ctrl-s42", "--run {OUT}/qwen-ctrl-s42 --data {PROC}/secvul/pairs.jsonl "
                                "--out {OUT}/scores/qwen-ctrl-s42_secvul.npy"),
        ("score-qwen-mut-cur-s42", "--run {OUT}/qwen-mut-cur-s42 --data {PROC}/secvul/pairs.jsonl "
                                   "--out {OUT}/scores/qwen-mut-cur-s42_secvul.npy"),
        ("score-mv-qwen-ctrl-s42", "--run {OUT}/qwen-ctrl-s42 --data {PROC}/mutations/valid.jsonl "
                                   "--out {OUT}/scores/qwen-ctrl-s42_mutvalid.npy"),
        ("score-mv-qwen-mut-cur-s42", "--run {OUT}/qwen-mut-cur-s42 --data {PROC}/mutations/valid.jsonl "
                                      "--out {OUT}/scores/qwen-mut-cur-s42_mutvalid.npy"),
    ],
    # next round (PLAN.md, "Next round"): the qwen-ctrl-s42 recipe with one change each; the
    # control's committed benchmark scores are the comparator. Qwen settings of qwen-ctrl-s42.
    "qwen-next": [
        ("qwen-clean-s42", "--train primevul --epochs 2 --select balanced --seed 42 "
                           "--tokens-per-batch 16384 --eval-tokens-per-batch 32768 "
                           "--verified-pairs tasks/memsafe/reports/runs/verify/primevul-train-v1.jsonl"),
        ("qwen-long4k-s42", "--train primevul --epochs 2 --select balanced --seed 42 "
                            "--tokens-per-batch 16384 --eval-tokens-per-batch 32768 --max-len 4096 --stride 3584"),
        ("score-qwen-clean-s42", "--run {OUT}/qwen-clean-s42 --data {PROC}/secvul/pairs.jsonl "
                                 "--out {OUT}/scores/qwen-clean-s42_secvul.npy"),
        ("score-qwen-long4k-s42", "--run {OUT}/qwen-long4k-s42 --data {PROC}/secvul/pairs.jsonl "
                                  "--out {OUT}/scores/qwen-long4k-s42_secvul.npy"),
    ],
    # names vs bugs (Dec 14): renaming identifiers costs qwen-ctrl-s42 0.069 on the benchmark
    # (reports/multipass.md). The same recipe with half the training units renamed, scored on the
    # original benchmark and on the identical renamed copy qwen-ctrl-s42 was scored on.
    "qwen-rename": [
        ("qwen-rename-s42", "--train primevul --epochs 2 --select balanced --seed 42 "
                            "--tokens-per-batch 16384 --eval-tokens-per-batch 32768 --rename-ids 0.5"),
        ("score-qwen-rename-s42", "--run {OUT}/qwen-rename-s42 --data {PROC}/secvul/pairs.jsonl "
                                  "--out {OUT}/scores/qwen-rename-s42_secvul.npy"),
        ("score-ren-qwen-rename-s42", "--run {OUT}/qwen-rename-s42 --data /tmp/secvul_renamed.jsonl "
                                      "--out {OUT}/scores/qwen-rename-s42-renamed_secvul.npy"),
    ],
    # does size help? Qwen3-1.7B vs Qwen3-0.6B, both 1 epoch of the same recipe (2 epochs of 1.7B
    # would not fit a 12 h session); final PrimeVul eval on a fixed subset (8,000 safe) to save time
    "qwen-size": [
        ("qwen17-s42", "--model Qwen/Qwen3-1.7B --train primevul --epochs 1 --select balanced --seed 42 "
                       "--tokens-per-batch 8192 --tokens-per-step 32768 --eval-tokens-per-batch 8192 --eval-limit 8000"),
        ("qwen06-1ep-s42", "--train primevul --epochs 1 --select balanced --seed 42 "
                           "--tokens-per-batch 16384 --tokens-per-step 32768 --eval-tokens-per-batch 32768 --eval-limit 8000"),
        ("score-qwen06-1ep-s42", "--run {OUT}/qwen06-1ep-s42 --data {PROC}/secvul/pairs.jsonl "
                                 "--out {OUT}/scores/qwen06-1ep-s42_secvul.npy"),
        ("score-qwen17-s42", "--run {OUT}/qwen17-s42 --data {PROC}/secvul/pairs.jsonl "
                             "--out {OUT}/scores/qwen17-s42_secvul.npy"),
    ],
    # a second epoch for the 1.7B: continue qwen17-s42's adapter (from dataset memsafe-qwen17) with
    # its own settings; --epoch-offset 1 draws epoch 2's sample, not a repeat of epoch 1's
    "qwen17-ep2": [
        ("qwen17-ep2-s42", "--model Qwen/Qwen3-1.7B --init-adapter /tmp/qwen17-s42/adapter --train primevul "
                           "--epochs 1 --epoch-offset 1 --select balanced --seed 42 "
                           "--tokens-per-batch 8192 --tokens-per-step 32768 --eval-tokens-per-batch 8192 --eval-limit 8000"),
        ("score-qwen17-ep2-s42", "--run {OUT}/qwen17-ep2-s42 --data {PROC}/secvul/pairs.jsonl "
                                 "--out {OUT}/scores/qwen17-ep2-s42_secvul.npy"),
    ],
}
# paired comparisons run after the full notebook: (A, B) -> "does B beat A?"
COMPARISONS = {
    "full": [("tfidf", "qwen-pv"), ("length", "qwen-pv"), ("tfidf", "qwen-pv-juliet"),
             ("qwen-pv", "qwen-pv-juliet"), ("qwen-pv-juliet", "qwen-pv-juliet-shortcut")],
    # Qwen vs encoder is tested afterwards, locally, on the downloaded score files of both jobs
    "encoder": [("tfidf", "enc-pv"), ("length", "enc-pv"), ("enc-pv", "enc-pv-juliet")],
    # each base vs enc-pv (UniXcoder) is tested locally on the committed enc-pv scores
    "bases": [("tfidf", "enc-mbert-pv"), ("length", "enc-mbert-pv"), ("tfidf", "enc-ettin-pv"),
              ("length", "enc-ettin-pv"), ("enc-mbert-pv", "enc-ettin-pv")],
    # each run vs enc-pv (seed 42, committed scores) is tested locally after the job
    "signal": [(a, b) for b in ("enc-sig-matched", "enc-sig-rename", "enc-sig-lines", "enc-sig-all")
               for a in ("tfidf", "length", "enc-sig-ctrl")]
              + [("tfidf", "enc-sig-ctrl"), ("length", "enc-sig-ctrl")],
    # same-seed pairs here; the pooled 2-seed test (the pre-registered endpoint) runs locally
    "mixed": [("enc-bal-ctrl-s42", "enc-mix-s42"), ("enc-bal-ctrl-s43", "enc-mix-s43")]
             + [(a, b) for b in ("enc-bal-ctrl-s42", "enc-mix-s42", "enc-bal-ctrl-s43", "enc-mix-s43")
                for a in ("tfidf", "length")],
    # the pre-registered endpoint (pooled, on the SecVulEval benchmark) runs in its own cell
    "megavul": [(a, b) for b in ("enc-mv-s42", "enc-mv-s43") for a in ("tfidf", "length")],
    "mutation": [(a, b) for b in ("enc-mut-cur-s42", "enc-mut-cur-s43", "enc-mut-s42", "enc-mut-s43")
                 for a in ("tfidf", "length")],
    # PrimeVul test; the pre-registered endpoint (SecVulEval benchmark) runs in its own cell
    "qwen-mutation": [("qwen-ctrl-s42", "qwen-mut-cur-s42"), ("tfidf", "qwen-mut-cur-s42"),
                      ("tfidf", "qwen-ctrl-s42"), ("length", "qwen-mut-cur-s42")],
    "qwen-next": [("tfidf", "qwen-clean-s42"), ("tfidf", "qwen-long4k-s42")],
    "qwen-size": [("qwen06-1ep-s42", "qwen17-s42"), ("tfidf", "qwen17-s42")],
    "qwen-rename": [("tfidf", "qwen-rename-s42"), ("qwen-ctrl-s42", "qwen-rename-s42")],
    "qwen17-ep2": [],  # its test split is eval-limited (8,000 safe): benchmark comparisons only
}
# extra data sets a mode needs (memsafe_data_combined / memsafe_data_mutations outputs)
NEED_EXTRA = {"megavul": ["megavul", "secvul"], "mutation": ["megavul", "secvul", "mutations"],
              "qwen-mutation": ["secvul", "mutations"], "qwen-next": ["secvul"], "qwen-size": ["secvul"],
              "qwen17-ep2": ["secvul"], "qwen-rename": ["secvul"]}
# sha256 of tta_variants.py --variant renamed on the benchmark (the file memsafe-tta scored)
RENAMED_BENCH_SHA256 = "e84241526bb0dbbb10243f19841368f841774806fdc1fede37bf4550e5f5baa4"
QWEN17_ADAPTER_SHA256 = "a75a93f19df73dc4b5760a00102f2174d0c061a2da503ef204232206f1946a1a"
TITLE = {"probe": "Qwen3-0.6B memory-bug classifier (probe)", "full": "Qwen3-0.6B memory-bug classifier",
         "encoder": "UniXcoder-base (125M) encoder tier",
         "bases": "encoder bases: ModernBERT-base vs Ettin-150m",
         "signal": "UniXcoder training-signal experiments (matched negatives, renaming, line loss)",
         "mixed": "UniXcoder mixed negatives vs control, 2 seeds, length-balanced selection",
         "megavul": "UniXcoder with MegaVul pairs added, and a half-data point, 2 seeds",
         "mutation": "UniXcoder on synthetic bug pairs (short first), then PrimeVul; and clean MegaVul pairs, 2 seeds",
         "qwen-mutation": "Qwen3-0.6B on synthetic bug pairs (short first), then PrimeVul, vs a fresh-LoRA control",
         "qwen-next": "Qwen3-0.6B with LLM-checked training pairs, and with 4k-token windows",
         "qwen-size": "Qwen3-1.7B vs Qwen3-0.6B, 1 epoch each",
         "qwen17-ep2": "Qwen3-1.7B, a second epoch from qwen17-s42",
         "qwen-rename": "Qwen3-0.6B trained with identifier renaming (half the units), scored on original and renamed code"}
NB_NAME = {"probe": "memsafe_qwen_probe.ipynb", "full": "memsafe_qwen.ipynb",
           "encoder": "memsafe_encoder.ipynb", "bases": "memsafe_encoder_bases.ipynb",
           "signal": "memsafe_encoder_signal.ipynb", "mixed": "memsafe_encoder_mixed.ipynb",
           "megavul": "memsafe_encoder_megavul.ipynb", "mutation": "memsafe_encoder_mutation.ipynb",
           "qwen-mutation": "memsafe_qwen_mutation.ipynb", "qwen-next": "memsafe_qwen_next.ipynb",
           "qwen-size": "memsafe_qwen_size.ipynb", "qwen17-ep2": "memsafe_qwen17_ep2.ipynb",
           "qwen-rename": "memsafe_qwen_rename.ipynb"}


def build(mode, commit, extra_args, juliet=True):
    runs = [(t, a + (" " + extra_args if extra_args and not t.startswith("score-") else "")) for t, a in RUNS[mode]]
    if not juliet:  # PrimeVul-only build: no NIST download
        runs = [(t, a.replace("--train primevul+juliet", "--train primevul")) for t, a in runs
                if mode == "probe" or "juliet" not in t]
    cells = [md(f"""
# memsafe Phase 4: {TITLE[mode]}

Thin wrapper around `tasks/memsafe/scripts/` on the `Sec-Suite` branch of
[boyatoid/Qwen-0.6b-Projects](https://github.com/boyatoid/Qwen-0.6b-Projects), pinned to
commit `{commit or 'branch head'}`. Kaggle settings: **Accelerator GPU T4 x2, Internet on**, then
*Save & Run All*. Everything this run produces is under `/kaggle/working/outputs`.

{"**Probe run**: measures throughput and memory on two short runs. Its metrics use a subset of valid/test and are **not** results." if mode == "probe" else "Runs: " + ", ".join(f"`{t}`" for t, _ in runs) + ". The bar is in `reports/baselines.md`: length-balanced pair-accuracy CI above 0.5, and beat TF-IDF (AUC 0.838, AP 0.131) in a paired bootstrap."}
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
COMPARISONS = {[c for c in COMPARISONS.get(mode, []) if juliet or "juliet" not in c[0] + c[1]]!r}
NEED_EXTRA = {NEED_EXTRA.get(mode, [])!r}   # from memsafe-data-combined / -mutations
import time; T_SESSION = time.time()   # session start, for the quota guard
""" + ("BUDGET_MIN = 365   # skip scoring that would end past ~6 h 05 min (quota about 6 h 20 min)\n"
       if mode == "qwen-mutation" else "")),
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
             md("## Data: from an attached Kaggle dataset if there is one, else rebuilt from the sources; "
                "either way proven to be the committed data"),
             code("""
t0 = time.time()
PROC = "tasks/memsafe/data/processed"
committed = json.load(open(f"{PROC}/MANIFEST.json"))["files"]

def find_input(marker):
    # attached datasets are mounted read-only somewhere under /kaggle/input (layout varies)
    hits = sorted(glob.glob(f"/kaggle/input/**/{marker}", recursive=True))
    return os.path.dirname(hits[0]) if hits else None

need = [f for f in committed if JULIET or f.startswith("primevul/")]
proc_in = find_input("primevul/test_paired.jsonl")      # .../primevul
proc_in = os.path.dirname(proc_in) if proc_in else None
raw_in = find_input("primevul/primevul_train.jsonl")    # .../primevul
raw_in = os.path.dirname(raw_in) if raw_in else None

if proc_in and all(os.path.exists(f"{proc_in}/{f}") for f in need):
    # 1) the memsafe-processed dataset: copy the split files in; verify_splits.py checks each one
    #    against the committed MANIFEST.json's sha256, so a stale dataset stops the notebook here
    SOURCE = "processed dataset " + proc_in
    for f in need:
        os.makedirs(os.path.dirname(f"{PROC}/{f}"), exist_ok=True)
        sh(f"cp {proc_in}/{f} {PROC}/{f}")
    sh(f"python3 {S}/verify_splits.py" + ("" if JULIET else " --only primevul"))
else:
    if proc_in:
        print("processed dataset found but incomplete, ignoring it:", proc_in)
    if raw_in:
        # 2) the memsafe-raw dataset (raw-cache layout): prepare_data.py re-checks each pinned
        #    sha256 and downloads only what is missing or wrong. Inputs are read-only: copy.
        SOURCE = "raw dataset " + raw_in
        sh(f"mkdir -p {RAW} && cp -r {raw_in}/. {RAW}/")
    else:
        SOURCE = "downloads (Hugging Face + NIST)"     # 3) no dataset attached
    if JULIET:
        sh(f"python3 {S}/prepare_data.py --raw {RAW} --download --workers {os.cpu_count()}")
        # prepare_data rewrites MANIFEST.json: it must come out identical to the committed one
        sh("git diff --exit-code --stat -- tasks/memsafe/data/processed/MANIFEST.json")
        sh(f"python3 {S}/verify_splits.py")   # exits 1 (and stops the notebook) on any mismatch
    else:
        sh(f"python3 {S}/prepare_data.py --raw {RAW} --download --skip-juliet")
        sh(f"python3 {S}/verify_splits.py --only primevul")   # hashes vs the committed MANIFEST.json
print(f"data from {SOURCE}: ready in {(time.time() - t0) / 60:.1f} min")

# extra sets built by memsafe_data_combined.ipynb, each checked against its committed manifest
import hashlib
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()
EXTRA = {"secvul/pairs.jsonl": ("tasks/memsafe/reports/secvul_bench.json", "pairs_jsonl_sha256"),
         "megavul/train.jsonl": ("tasks/memsafe/reports/megavul_train.json", "train_jsonl_sha256"),
         "mutations/train.jsonl": ("tasks/memsafe/reports/mutations.json", "train_jsonl_sha256"),
         "mutations/valid.jsonl": ("tasks/memsafe/reports/mutations.json", "valid_jsonl_sha256")}
for f, (man, key) in EXTRA.items():
    hit = find_input(f)
    if hit:
        os.makedirs(os.path.dirname(f"{PROC}/{f}"), exist_ok=True)
        sh(f"cp {hit}/{os.path.basename(f)} {PROC}/{f}")
        got, want = sha256(f"{PROC}/{f}"), json.load(open(man))[key]
        assert got == want, f"{f}: sha256 {got} != committed {want} ({man})"
        print(f"{f}: from {hit}, sha256 matches {man}")
    elif f.split("/")[0] in globals().get("NEED_EXTRA", []):
        raise SystemExit(f"{f} not attached (kaggle_run.py push --kernel <user>/memsafe-data-combined, -mutations)")
"""),
             md("## Training runs (one per GPU at a time; progress lines are streamed below)"),
             code("""
os.makedirs(OUT, exist_ok=True)

def launch(tag, args, gpu):
    log = open(f"{OUT}/{tag}.log", "w")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1",
           "TOKENIZERS_PARALLELISM": "false"}
    args = args.replace('{OUT}', OUT).replace('{PROC}', PROC)
    if tag.startswith("score-"):  # score_model.py on a finished run (no training)
        os.makedirs(f"{OUT}/scores", exist_ok=True)
        et = 8192 if "qwen17" in tag else 16384 if "qwen" in tag else 32768  # Qwen at 32k ran out of memory on a T4
        cmd = f"python3 {S}/score_model.py {args} --device cuda --eval-tokens {et}"
    else:
        script = "train_encoder.py" if tag.startswith("enc-") else "train_qwen.py"
        cmd = f"python3 {S}/{script} --tag {tag} --out {OUT} {args}"
    print(f"== GPU{gpu} start {tag}: {cmd}", flush=True)
    return subprocess.Popen(cmd.split(), stdout=log, stderr=subprocess.STDOUT, env=env)

import re
def deps(args):  # runs this one starts from ({OUT}/<run>/model or /adapter) or scores (--run): wait for them
    return [x or y for x, y in re.findall(r"\\{OUT\\}/([\\w.-]+)/(?:model|adapter)|--run \\{OUT\\}/([\\w.-]+)", args)]

# Kaggle GPU quota (user, Dec 10: about 6 h 20 min left): a scoring job that would not finish
# inside the budget is skipped, so the session ends and saves its output instead of being cut off
BUDGET_MIN = globals().get("BUDGET_MIN", 10 ** 9)
SCORE_MIN = {"score-": 30, "score-mv-": 8}

queue, running, seen, rc = list(RUNS), {}, {}, {}
t0 = time.time()
while queue or running:
    for tag, args in list(queue):  # a run whose base run failed is skipped
        if any(d in rc and rc[d] != 0 for d in deps(args)):
            print(f"== skip {tag}: base run failed", flush=True)
            rc[tag] = "skipped"
            queue.remove((tag, args))
    for g in range(NGPU):
        ready = [q for q in queue if all(rc.get(d) == 0 for d in deps(q[1]))]
        if g not in running and ready:
            tag, args = ready[0]
            queue.remove(ready[0])
            if tag.startswith("score-"):
                need = SCORE_MIN["score-mv-" if tag.startswith("score-mv-") else "score-"]
                if (time.time() - T_SESSION) / 60 + need > BUDGET_MIN:
                    print(f"== skip {tag}: would pass the {BUDGET_MIN}-min quota budget", flush=True)
                    rc[tag] = "skipped (quota)"
                    continue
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
    if t.startswith("score-"):
        continue
    if os.path.exists(p):
        res.update(json.load(open(p)))

def fmt(v, ci=None):
    if v is None:
        return "-"
    return f"{v:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")

hdr = ("| model | AUC | AP | length-balanced pair acc | pair acc (raw) | F1@thr | recall@5% | AUC Q1 (shortest) | "
       "unseen AUC | type macro-F1 | best ep | train min |")
rows = [hdr, "|" + "---|" * 12]
for name, r in [("tfidf (bar)", base["tfidf"]), ("length", base["length"])] + list(res.items()):
    ci = r.get("ci95", {})
    run = r.get("run", {})
    rows.append(f"| {name} | {fmt(r['auc'], ci.get('auc'))} | {fmt(r['ap'], ci.get('ap'))} | "
                f"{fmt(r.get('pair_acc_len_balanced'), r.get('pair_acc_len_balanced_ci95'))} | "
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
    if mode in ("megavul", "mutation"):
        pooled = {"megavul": ("mv", "half"), "mutation": ("mut-cur", "mv1", "mut")}[mode]
        cells += [md("## The SecVulEval pair benchmark: every run, plus the pre-registered pooled test"),
                  code("""
BENCH = f"{PROC}/secvul/pairs.jsonl"
os.makedirs(f"{OUT}/scores", exist_ok=True)
for t, _ in RUNS:
    if rc.get(t) == 0:
        sh(f"CUDA_VISIBLE_DEVICES=0 python3 {S}/score_model.py --run {OUT}/{t} --data {BENCH} "
           f"--out {OUT}/scores/{t}_secvul.npy --device cuda --eval-tokens {16384 if 'qwen' in t else 32768}")
sh(f"cp {OUT}/scores/*_secvul.npy tasks/memsafe/reports/scores/")
runs = " ".join(t for t, _ in RUNS if rc.get(t) == 0)
sh(f"python3 {S}/length_balanced_pairs.py --data {BENCH} --split secvul "
   f"--models enc-bal-ctrl-s42 enc-bal-ctrl-s43 {runs} --out {OUT}/length_balanced_secvul.json")
X = ("--extra-results tasks/memsafe/reports/runs/enc-bal-ctrl-s42/metrics.json "
     "tasks/memsafe/reports/runs/enc-bal-ctrl-s43/metrics.json " + " ".join(f"{OUT}/{t}/metrics.json" for t in runs.split()))
if os.path.exists(f"{PROC}/mutations/valid.jsonl"):  # held-out synthetic pairs (unseen projects)
    for t in runs.split():
        sh(f"CUDA_VISIBLE_DEVICES=0 python3 {S}/score_model.py --run {OUT}/{t} --data {PROC}/mutations/valid.jsonl "
           f"--out {OUT}/scores/{t}_mutvalid.npy --device cuda --eval-tokens {16384 if 'qwen' in t else 32768}")
for b in POOLED:
    if all(rc.get(f"enc-{b}-s{s}") == 0 for s in (42, 43)):
        sh(f"python3 {S}/compare_models.py --pool --a enc-bal-ctrl-s42 enc-bal-ctrl-s43 --b enc-{b}-s42 enc-{b}-s43 "
           f"--data {BENCH} --split secvul {X} --out {OUT}/pooled_{b}_vs_ctrl_secvul.json")
""".replace("POOLED", repr(pooled)))]
    if mode == "qwen-mutation":
        cells += [md("## The pre-registered test: curriculum vs control on the SecVulEval benchmark"),
                  code("""
BENCH = f"{PROC}/secvul/pairs.jsonl"
done = [t for t in ("qwen-ctrl-s42", "qwen-mut-cur-s42") if os.path.exists(f"{OUT}/scores/{t}_secvul.npy")]
print("benchmark scores:", done, "| return codes:", rc)
sh(f"cp {OUT}/scores/*.npy tasks/memsafe/reports/scores/ 2>/dev/null || true")
X = "--extra-results " + " ".join(f"{OUT}/{t}/metrics.json" for t in done)
if done:
    sh(f"python3 {S}/length_balanced_pairs.py --data {BENCH} --split secvul --models qwen-pv {' '.join(done)} "
       f"--out {OUT}/length_balanced_secvul.json", check=False)
if len(done) == 2:
    sh(f"python3 {S}/compare_models.py --a qwen-ctrl-s42 --b qwen-mut-cur-s42 --data {BENCH} --split secvul "
       f"{X} --out {OUT}/compare_mut-cur_vs_ctrl_secvul.json")
""")]
    if mode == "qwen-rename":  # the renamed benchmark, identical to the one memsafe-tta scored
        at = next(i for i, c in enumerate(cells) if "## Training runs" in "".join(c["source"]))
        cells.insert(at, code(f"""
RENAMED_SHA = {RENAMED_BENCH_SHA256!r}
sh(f"python3 {{S}}/tta_variants.py --data {{PROC}}/secvul/pairs.jsonl --variant renamed --seed 0 --out /tmp/secvul_renamed.jsonl")
got = sha256("/tmp/secvul_renamed.jsonl")
assert got == RENAMED_SHA, f"renamed benchmark sha256 {{got}} != {{RENAMED_SHA}}"
print("renamed benchmark matches the one qwen-ctrl-s42 was scored on")
"""))
    if mode == "qwen17-ep2":  # the first epoch's adapter, from the private dataset memsafe-qwen17
        at = next(i for i, c in enumerate(cells) if "## Training runs" in "".join(c["source"]))
        cells.insert(at, code(f"""
QWEN17_SHA = {QWEN17_ADAPTER_SHA256!r}   # adapter_model.safetensors of qwen17-s42 (reports/qwen_size.md)
hit = find_input("qwen17-s42/adapter/adapter_model.safetensors")
assert hit, "attach the dataset boyatoid/memsafe-qwen17"
got = sha256(f"{{hit}}/adapter_model.safetensors")
assert got == QWEN17_SHA, f"qwen17-s42 adapter sha256 {{got}} != {{QWEN17_SHA}}"
sh(f"rm -rf /tmp/qwen17-s42 && cp -r {{os.path.dirname(hit)}} /tmp/qwen17-s42 && ls -la /tmp/qwen17-s42/adapter")
"""))
    if mode in ("qwen-next", "qwen-size", "qwen17-ep2", "qwen-rename"):
        pairs = {"qwen-rename": [("qwen-ctrl-s42", "qwen-rename-s42")],"qwen-next": [("qwen-ctrl-s42", "qwen-clean-s42"), ("qwen-ctrl-s42", "qwen-long4k-s42")],
                 "qwen-size": [("qwen06-1ep-s42", "qwen17-s42")],
                 "qwen17-ep2": [("qwen-ctrl-s42", "qwen17-ep2-s42"), ("qwen17-s42", "qwen17-ep2-s42")]}[mode]
        cells += [md("## The pre-registered tests on the SecVulEval benchmark (PLAN.md, next round)"),
                  code("""
BENCH = f"{PROC}/secvul/pairs.jsonl"
sh(f"cp {OUT}/scores/*_secvul.npy tasks/memsafe/reports/scores/ 2>/dev/null || true")
done = [t for t, _ in RUNS if not t.startswith("score-") and os.path.exists(f"{OUT}/scores/{t}_secvul.npy")]
print("benchmark scores:", done, "| return codes:", rc)
X = "--extra-results tasks/memsafe/reports/runs/qwen-ctrl-s42/metrics.json " + " ".join(f"{OUT}/{t}/metrics.json" for t in done)
if done:
    sh(f"python3 {S}/length_balanced_pairs.py --data {BENCH} --split secvul --models qwen-ctrl-s42 {' '.join(done)} "
       f"--out {OUT}/length_balanced_secvul.json", check=False)
for a_, b_ in PAIRS:
    if all(os.path.exists(f"tasks/memsafe/reports/scores/{m}_secvul.npy") for m in (a_, b_)):
        sh(f"python3 {S}/compare_models.py --a {a_} --b {b_} --data {BENCH} --split secvul {X} "
           f"--out {OUT}/compare_{b_}_vs_{a_}_secvul.json", check=False)
""".replace("PAIRS", repr(pairs)))]
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
    return nb



# scoring-only job: every trained model, read from the earlier notebooks' outputs (attached with
# kaggle_run.py push --kernel ...), scores the SecVulEval pair benchmark; then the line-hit check.
SCORE_RUNS = ["qwen-pv", "qwen-pv-juliet", "qwen-pv-juliet-shortcut",
              "enc-bal-ctrl-s42", "enc-bal-ctrl-s43", "enc-mix-s42", "enc-mix-s43",
              "enc-pv", "enc-pv-juliet", "enc-sig-ctrl", "enc-sig-matched", "enc-sig-rename",
              "enc-sig-lines", "enc-sig-all", "enc-mbert-pv", "enc-ettin-pv"]
SCORE_KERNELS = ["memsafe-qwen", "memsafe-encoder", "memsafe-encoder-bases", "memsafe-encoder-signal",
                 "memsafe-encoder-mixed", "memsafe-data-raw"]


def build_score(commit, runs=None, kernels=None, checks=("qwen-pv", "enc-pv"), line_hits=True,
                eval_tokens=None, variants=(), title="score every trained model on the SecVulEval pair benchmark, and the line-hit check"):
    """GPU notebook: rebuild the SecVulEval benchmark (must match the committed manifest), check
    the GPU scorer against stored valid scores, score the benchmark with every run, line hits."""
    SCORE_RUNS = runs or globals()["SCORE_RUNS"]
    SCORE_KERNELS = kernels or globals()["SCORE_KERNELS"]
    base = build("mixed", commit, "", juliet=False)["cells"]  # reuse: imports/GPU check, pip, clone, data
    cells = [md(f"""
# memsafe: {title}

No training. Models are read from earlier notebooks' outputs, attached as inputs
({", ".join(f"`{k}`" for k in SCORE_KERNELS)}). Pinned to commit `{commit or 'branch head'}`.
Settings: **GPU T4 x2, Internet on**. Outputs under `/kaggle/working/outputs`.

1. Data: PrimeVul splits (checked against `MANIFEST.json`), then the benchmark rebuilt with
   `build_pair_bench.py`; its manifest must be identical to the committed
   `reports/secvul_bench.json` (same pairs, byte for byte).
2. Check: `score_model.py` on 600 valid rows (all pairs first) with {", ".join(f"`{c}`" for c in checks)},
   against the scores those runs stored.
3. Score the benchmark with {len(SCORE_RUNS)} runs.{" 4. `line_hits.py` on PrimeVul valid/test (the pre-registered check) and on the benchmark." if line_hits else ""}
"""),
             code(f"""
REPO = "https://github.com/boyatoid/Qwen-0.6b-Projects"
BRANCH = "Sec-Suite"
COMMIT = {commit!r}
JULIET = False
SRC = "/tmp/repo"
RAW = "/tmp/memsafe-raw"
OUT = "/kaggle/working/outputs"
SCORE_RUNS = {SCORE_RUNS!r}
CHECKS = {list(checks)!r}
LINE_HITS = {line_hits!r}
EVAL_TOKENS = {dict(eval_tokens or {})!r}  # per-run scoring batch (tokens); default 16k Qwen, 32k encoders
SECVUL_URL = "https://huggingface.co/datasets/arag0rn/SecVulEval/resolve/bde3e7c3225cc61c9ad727133737255428a2ea3d/data/train-00000-of-00001.parquet"
""")] + base[2:7] + [
             md("## The benchmark, rebuilt and proven identical to the committed one"),
             code("""
t0 = time.time()
rawpv = sorted(glob.glob("/kaggle/input/**/primevul/primevul_train_paired.jsonl", recursive=True))
assert rawpv, "raw PrimeVul not attached (kaggle_run.py push --kernel boyatoid/memsafe-data-raw)"
RAWPV = os.path.dirname(rawpv[0])
sh(f"mkdir -p /tmp/secvul && curl -sSfL --retry 5 -o /tmp/secvul/train.parquet {SECVUL_URL}")
sh(f"python3 {S}/build_pair_bench.py --parquet /tmp/secvul/train.parquet --primevul-raw {RAWPV}")
sh("git diff --exit-code --stat -- tasks/memsafe/reports/secvul_bench.json")  # same pairs as committed
BENCH = "tasks/memsafe/data/processed/secvul/pairs.jsonl"
print(f"benchmark ready in {(time.time() - t0) / 60:.1f} min")
"""),
             md("## Jobs, one per GPU at a time"),
             code("""
os.makedirs(f"{OUT}/scores", exist_ok=True)
RUN_DIR = {}
for r in SCORE_RUNS:
    hit = sorted(glob.glob(f"/kaggle/input/**/outputs/{r}/metrics.json", recursive=True))
    assert hit, f"run {r} not found under /kaggle/input"
    RUN_DIR[r] = os.path.dirname(hit[0])
print(json.dumps(RUN_DIR, indent=1))
V = "tasks/memsafe/data/processed/primevul/valid.jsonl"

def score(r, data, out, extra=""):
    et = EVAL_TOKENS.get(r, 16384 if r.startswith("qwen") else 32768)
    return f"python3 {S}/score_model.py --run {RUN_DIR[r]} --data {data} --out {out} --device cuda --eval-tokens {et} {extra}"

sig = lambda r: RUN_DIR[r]
JOBS = [(f"check-{r}", score(r, V, f"{OUT}/check_{r}_valid600.npy", "--limit 600 --pairs-first")) for r in CHECKS]
JOBS += [(f"secvul-{r}", score(r, BENCH, f"{OUT}/scores/{r}_secvul.npy")) for r in SCORE_RUNS]
LH = (f"--runs {sig('enc-sig-lines')} {sig('enc-sig-all')} --gxi {sig('enc-sig-lines')} {sig('enc-pv')} "
      f"--device cuda") if LINE_HITS else ""
JOBS += [] if not LINE_HITS else [("lines-primevul", f"python3 {S}/line_hits.py {LH} --split valid test --out {OUT}/line_hits.json"),
         ("lines-secvul", f"python3 {S}/line_hits.py {LH} --split secvul --data {BENCH} --out {OUT}/line_hits_secvul.json")]

def launch(tag, cmd, gpu):
    log = open(f"{OUT}/{tag}.log", "w")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
    print(f"== GPU{gpu} start {tag}", flush=True)
    return subprocess.Popen(cmd.split(), stdout=log, stderr=subprocess.STDOUT, env=env)

queue, running, rc, t0 = list(JOBS), {}, {}, time.time()
while queue or running:
    for g in range(NGPU):
        if g not in running and queue:
            tag, cmd = queue.pop(0)
            running[g] = (tag, launch(tag, cmd, g))
    time.sleep(15)
    for g, (tag, p) in list(running.items()):
        if p.poll() is not None:
            rc[tag] = p.returncode
            tail = open(f"{OUT}/{tag}.log", errors="replace").read().splitlines()
            print(f"== GPU{g} {tag} rc={p.returncode} at {(time.time() - t0) / 60:.1f} min | {tail[-1] if tail else ''}", flush=True)
            if p.returncode:
                print("\\n".join(tail[-40:]), flush=True)
            del running[g]
print("return codes:", rc)
"""),
             md("## Checks and a first look (the analysis runs locally on the downloaded scores)"),
             code("""
import numpy as np
for r in CHECKS:
    p = f"{OUT}/check_{r}_valid600.npy"
    if os.path.exists(p):
        s, idx = np.load(p), np.load(p.replace(".npy", "_idx.npy"))
        ref = np.load(f"{RUN_DIR[r]}/{r}_valid.npy").astype(float)
        d = np.abs(s - ref[idx])
        print(f"{r}: GPU re-score vs stored valid scores on {len(idx)} rows: max |diff| {d.max():.2e}, mean {d.mean():.2e}")
"""),
             code("""
# length_balanced_pairs.py reads reports/scores; point it at this run's scores instead
sh(f"cp {OUT}/scores/*_secvul.npy tasks/memsafe/reports/scores/ 2>/dev/null; "
   f"python3 {S}/length_balanced_pairs.py --data {BENCH} --split secvul --models " + " ".join(SCORE_RUNS)
   + f" --out {OUT}/length_balanced_secvul.json", check=False)
for f in ("line_hits.json", "line_hits_secvul.json"):
    if os.path.exists(f"{OUT}/{f}"):
        print(f, json.dumps({s: {m: {k: v[k] for k in ("top1", "top5", "top5_minus_random", "top5_minus_random_ci95")}
                                 for m, v in d["methods"].items()} for s, d in json.load(open(f"{OUT}/{f}")).items()}, indent=1))
sh(f"du -sh {OUT}/* | sort -h | tail -8")
"""),
             ]
    if variants:
        cells = [_with_variants(c, variants) for c in cells]
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
    return nb


def _with_variants(cell, variants):
    """build_score with tta variants: score rewritten copies of the benchmark, not the original.
    A post-edit, so notebooks built without variants stay byte-identical."""
    src = "".join(cell["source"])
    edits = [
        ("3. Score the benchmark with ",
         "3. Score rewritten copies of the benchmark (" + ", ".join(f"`{v}` seed {sd}" for v, sd in variants)
         + "; `tta_variants.py`), not the original text, with "),
        ("EVAL_TOKENS = ", f"VARIANTS = {list(variants)!r}  # (tta_variants.py variant, seed)\nEVAL_TOKENS = "),
        ('JOBS += [(f"secvul-{r}", score(r, BENCH, f"{OUT}/scores/{r}_secvul.npy")) for r in SCORE_RUNS]\n',
         'SCORED = []\n'
         'for v, sd in VARIANTS:\n'
         '    vtag = f"{v}{sd or \'\'}"\n'
         '    vdata = f"/tmp/secvul_{vtag}.jsonl"\n'
         '    sh(f"python3 {S}/tta_variants.py --data {BENCH} --variant {v} --seed {sd} --out {vdata}")\n'
         '    for r in SCORE_RUNS:\n'
         '        JOBS.append((f"secvul-{r}-{vtag}", score(r, vdata, f"{OUT}/scores/{r}-{vtag}_secvul.npy")))\n'
         '        SCORED.append(f"{r}-{vtag}")\n'),
        ('" ".join(SCORE_RUNS)', '" ".join(SCORED)'),
    ]
    for a, b in edits:
        if a in src:
            src = src.replace(a, b, 1)
    return {**cell, "source": src.splitlines(keepends=True)}


# the two extra passes for the voting test (user, Dec 13); fixed in PLAN.md before any benchmark
# variant score exists
TTA_VARIANTS = [("nocomment", 0), ("renamed", 0)]


W8_PINS = ("torch==2.15.0", "transformers==5.26.0", "peft==0.22.0", "tokenizers==0.23.3", "onnx==1.23.2",
           "onnxscript==0.7.2", "onnxruntime==1.29.0")


def build_w8_bench(commit, shard, n_shards, run="qwen-ctrl-s42", source="memsafe-qwen-mutation", rows=None,
                   keep_model=False, what="Qwen"):
    """CPU notebook: export a trained Qwen run to ONNX and shrink it (export_onnx.py --scheme w8) from its
    adapter, then score one contiguous shard of the SecVulEval pair benchmark (or of its first `rows`
    rows) with it. keep_model also copies the shrunk model to the outputs."""
    span = "the benchmark" if rows is None else f"the first {rows} benchmark rows ({rows // 2} pairs)"
    cells = [md(f"""
# memsafe: weight-only int8 {what} on the SecVulEval benchmark, shard {shard + 1} of {n_shards}

No training and no GPU. The adapter comes from the `{source}` notebook's output; the
benchmark and PrimeVul valid from the `memsafe-combined-jmps` dataset (both checked against the
committed sha256s). Pinned to commit `{commit or 'branch head'}`, with the same library versions as the
local export. Settings: **Accelerator None (CPU), Internet on**. Outputs under `/kaggle/working/outputs`.

1. `export_onnx.py --attn eager --scheme w8`: merges the LoRA, exports fp32 ONNX, checks it against
   PyTorch on 50 valid functions (stops if max |dP| > 1e-4), then writes `model.w8.onnx`.
2. Scores rows [{shard}/{n_shards}, {shard + 1}/{n_shards}) of {span} with ONNX Runtime on CPU.{"""
3. Copies the shrunk model (`model.w8.onnx*`, tokenizer, `export.json`) to the outputs.""" if keep_model else ""}
"""),
             code(f"""
REPO = "https://github.com/boyatoid/Qwen-0.6b-Projects"
BRANCH = "Sec-Suite"
COMMIT = {commit!r}
SHARD, N_SHARDS = {shard}, {n_shards}
RUN_NAME, ROWS, KEEP_MODEL = {run!r}, {rows!r}, {keep_model!r}
PINS = {list(W8_PINS)!r}
SRC = "/tmp/repo"
OUT = "/kaggle/working/outputs"
EXPORT = "/tmp/w8"
"""),
             code("""
import os, subprocess, sys, time, json, glob, hashlib

def sh(cmd, check=True):
    print("$", cmd, flush=True)
    p = subprocess.run(cmd, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(p.stdout[-20000:], flush=True)
    if check and p.returncode:
        raise SystemExit(f"command failed ({p.returncode}): {cmd}")
    return p

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

print(sys.version)
sh("nproc; free -g | head -2; df -h /tmp /kaggle/working | tail -2; lscpu | grep -iE 'model name|flags' | cut -c1-200")
t0 = time.time()
# the same versions as the local export; if this Python has no wheel for one of them, fall back to the
# image's torch/transformers with ONNX Runtime still pinned (the downloaded scores are compared with
# rows scored locally either way)
if sh(f"{sys.executable} -m pip install -q --extra-index-url https://download.pytorch.org/whl/cpu " + " ".join(PINS),
      check=False).returncode:
    sh(f"{sys.executable} -m pip install -q 'transformers>=4.56' 'peft>=0.17' tokenizers onnx onnxscript onnxruntime==1.29.0")
# the image's torchvision/torchaudio are built for its own torch and break `import transformers` once
# torch is replaced; nothing here uses them
sh(f"{sys.executable} -m pip uninstall -y -q torchao torchvision torchaudio || true")
sh(f"{sys.executable} -m pip list 2>/dev/null | grep -iE '^(torch|torchvision|transformers|peft|tokenizers|onnx|onnxscript|onnxruntime|numpy) '")
sh(f"{sys.executable} -c 'import peft, transformers; print(transformers.__version__, peft.__version__)'")
print(f"pip in {(time.time() - t0) / 60:.1f} min")
"""),
             code("""
if not os.path.isdir(SRC):
    sh(f"git clone -q --branch {BRANCH} {REPO} {SRC}")
if COMMIT:
    sh(f"git -C {SRC} checkout -q {COMMIT}")
sh(f"git -C {SRC} log --oneline -1")
os.chdir(SRC)
S = "tasks/memsafe/scripts"

def find(marker):
    hits = sorted(glob.glob(f"/kaggle/input/**/{marker}", recursive=True))
    assert hits, f"{marker} not found under /kaggle/input"
    return hits[0]

BENCH = find("secvul/pairs.jsonl")
VALID = find("primevul/valid.jsonl")
RUN = os.path.dirname(find(f"outputs/{RUN_NAME}/metrics.json"))
want_b = json.load(open("tasks/memsafe/reports/secvul_bench.json"))["pairs_jsonl_sha256"]
want_v = json.load(open("tasks/memsafe/data/processed/MANIFEST.json"))["files"]["primevul/valid.jsonl"]
want_v = want_v["sha256"] if isinstance(want_v, dict) else want_v
assert sha256(BENCH) == want_b, "benchmark differs from the committed one"
assert sha256(VALID) == want_v, "PrimeVul valid differs from the committed one"
print("inputs ok:", BENCH, VALID, RUN, sorted(os.listdir(RUN)))
"""),
             md("## Export and shrink"),
             code("""
t0 = time.time()
sh(f"python3 {S}/export_onnx.py --run {RUN} --out {EXPORT} --attn eager --scheme w8 --check-data {VALID}")
meta = json.load(open(f"{EXPORT}/export.json"))
print(json.dumps(meta, indent=1))
print(f"export in {(time.time() - t0) / 60:.1f} min; model.w8.onnx {os.path.getsize(f'{EXPORT}/model.w8.onnx') / 1e6:.0f} MB")
os.makedirs(OUT, exist_ok=True)
for f in ("export.json",):
    sh(f"cp {EXPORT}/{f} {OUT}/")
"""),
             md("## Score this shard"),
             code("""
rows = open(BENCH).readlines()[:ROWS]
lo, hi = SHARD * len(rows) // N_SHARDS, (SHARD + 1) * len(rows) // N_SHARDS
part = f"/tmp/shard{SHARD}.jsonl"
open(part, "w").writelines(rows[lo:hi])
name = f"{RUN_NAME}-w8_secvul.shard{SHARD}"
t0 = time.time()
p = sh(f"python3 {S}/score_model.py --run {EXPORT} --onnx model.w8.onnx --data {part} "
       f"--threads {os.cpu_count()} --chunk 100 --out {OUT}/{name}.npy", check=False)
open(f"{OUT}/{name}.log", "w").write(p.stdout)
assert p.returncode == 0, "scoring failed"
json.dump({"shard": SHARD, "n_shards": N_SHARDS, "rows": [lo, hi], "minutes": (time.time() - t0) / 60,
           "model.w8.onnx_sha256": meta.get("model.w8.onnx_sha256"), "commit": COMMIT},
          open(f"{OUT}/{name}.json", "w"), indent=1)
print(f"rows {lo}:{hi} scored in {(time.time() - t0) / 60:.1f} min")
if KEEP_MODEL:
    sh(f"mkdir -p {OUT}/model && cp {EXPORT}/model.w8.onnx* {EXPORT}/export.json {EXPORT}/tokenizer* {OUT}/model/ "
       f"&& ls -la {OUT}/model")
"""),
             ]
    return {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


DATA_README = {
    "raw": """# memsafe-raw

Raw sources for the memsafe datasets, in the layout `prepare_data.py --raw <dir>` reads:

- `primevul/primevul_{train,valid,test}{,_paired}.jsonl`: PrimeVul v0.1 from the Hugging Face
  dataset `Andrefty/PrimeVul-v0.1-hf` at revision `c1d8f5c5ce52955f9921a76f0d24706f7fe379a6`.
  Each file's sha256 is pinned in `audit_code_data.PV_SHA256` and was checked on download.
- `juliet_nist/juliet-1.3.zip`: the Juliet C/C++ 1.3 test suite from NIST SARD
  (https://samate.nist.gov/SARD/test-suites/112), sha256 `ada9d7e1...f38eb` checked on download.

`SHA256SUMS` lists every file. Built by `memsafe_data_raw.ipynb` from
https://github.com/boyatoid/Qwen-0.6b-Projects (branch `Sec-Suite`, commit `{commit}`).
The sources' own terms apply; this copy is kept private.
""",
    "processed": """# memsafe-processed

The memsafe function-level splits (`primevul/{train,valid,test,test_paired}.jsonl`,
`juliet/{clean,shortcut}/{train,valid}.jsonl`) and their `MANIFEST.json`.

Built by `memsafe_data_processed.ipynb` from the raw sources with `prepare_data.py`, from
https://github.com/boyatoid/Qwen-0.6b-Projects (branch `Sec-Suite`, commit `{commit}`). The
build's MANIFEST.json was byte-identical to the committed one, and `verify_splits.py` passed.
Notebooks that use this dataset re-check every file against the committed MANIFEST.json.
How the splits were made: `tasks/memsafe/reports/data_splits.md`. The sources' own terms
apply; this copy is kept private.
""",
    "mutations": """# memsafe-data-mutations

Synthetic memory-bug pairs for TRAINING (`mutations/train.jsonl`) and a held-out diagnostic set
from unseen projects (`mutations/valid.jsonl`): one bug injected into a real PrimeVul train
safe function by `mutate_c.py`, paired with the original. Identical to the committed
`reports/mutations.json`. Built by `memsafe_data_mutations.ipynb` from
https://github.com/boyatoid/Qwen-0.6b-Projects (branch `Sec-Suite`, commit `{commit}`).
""",
    "combined": """# memsafe-data-combined

Every memsafe data set in one place, for training notebooks to attach (`--kernel`):
- `primevul/`, `juliet/` and `MANIFEST.json`: the processed splits (verify_splits.py passed);
- `secvul/pairs.jsonl`: the SecVulEval pair benchmark (TEST ONLY), identical to the committed
  `reports/secvul_bench.json`;
- `megavul/train.jsonl`: extra TRAINING pairs and safe functions from MegaVul (GPL-3.0),
  identical to the committed `reports/megavul_train.json`.

Built by `memsafe_data_combined.ipynb` from https://github.com/boyatoid/Qwen-0.6b-Projects
(branch `Sec-Suite`, commit `{commit}`). The sources' own terms apply; this copy is kept private.
""",
}


def build_data(kind, commit):
    """CPU notebook whose /kaggle/working output becomes the memsafe-<kind> Kaggle dataset."""
    readme = DATA_README[kind].replace("{commit}", commit or "branch head")
    cells = [md(f"""
# memsafe data: build the `memsafe-{kind}` dataset (CPU only, no GPU needed)

Settings: **Accelerator None, Internet on**, then *Save & Run All*. When it finishes, open the
notebook's **Output** and choose **New Dataset** (private), named `memsafe-{kind}`. The training
notebooks look for it under `/kaggle/input` and check every file against the committed
`MANIFEST.json` before using it.
"""),
             code(f"""
REPO = "https://github.com/boyatoid/Qwen-0.6b-Projects"
BRANCH = "Sec-Suite"
COMMIT = {commit!r}
SRC = "/tmp/repo"
W = "/kaggle/working"
README = {readme!r}
SECVUL_URL = "https://huggingface.co/datasets/arag0rn/SecVulEval/resolve/bde3e7c3225cc61c9ad727133737255428a2ea3d/data/train-00000-of-00001.parquet"
"""),
             code("""
import glob, hashlib, json, os, subprocess, sys, time

def sh(cmd, check=True):
    print("$", cmd, flush=True)
    p = subprocess.run(cmd, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(p.stdout[-20000:], flush=True)
    if check and p.returncode:
        raise SystemExit(f"command failed ({p.returncode}): {cmd}")
    return p

if not os.path.isdir(SRC):
    sh(f"git clone -q --branch {BRANCH} {REPO} {SRC}")
if COMMIT:
    sh(f"git -C {SRC} checkout -q {COMMIT}")
sh(f"git -C {SRC} log --oneline -1")
os.chdir(SRC)
S = "tasks/memsafe/scripts"
sys.path.insert(0, S)
"""),
             ]
    if kind == "mutations":
        cells.append(code("""
sh(f"{sys.executable} -m pip install -q tree-sitter==0.27.0 tree-sitter-c==0.24.2")
t0 = time.time()
PROC = "tasks/memsafe/data/processed"
def find_input(marker):
    hits = sorted(glob.glob(f"/kaggle/input/**/{marker}", recursive=True))
    return os.path.dirname(hits[0]) if hits else None
# PrimeVul splits and the benchmark from the combined dataset, checked against the committed manifests
proc_in = os.path.dirname(find_input("primevul/test_paired.jsonl"))
for f in json.load(open(f"{PROC}/MANIFEST.json"))["files"]:
    os.makedirs(os.path.dirname(f"{PROC}/{f}"), exist_ok=True)
    sh(f"cp {proc_in}/{f} {PROC}/{f}")
sh(f"python3 {S}/verify_splits.py")
os.makedirs(f"{PROC}/secvul", exist_ok=True)
sh(f"cp {proc_in}/secvul/pairs.jsonl {PROC}/secvul/pairs.jsonl")
sys.path.insert(0, S)
from prepare_data import sha256 as _sha
assert _sha(f"{PROC}/secvul/pairs.jsonl") == json.load(open("tasks/memsafe/reports/secvul_bench.json"))["pairs_jsonl_sha256"]
# the synthetic pairs: must be byte-identical to the committed reports/mutations.json
sh(f"python3 {S}/mutate_c.py --selftest")
sh(f"python3 {S}/mutate_c.py --n 10000")
sh("git diff --exit-code --stat -- tasks/memsafe/reports/mutations.json")
sh(f"mkdir -p {W}/mutations && cp {PROC}/mutations/*.jsonl {W}/mutations/")
print(f"built and verified in {(time.time() - t0) / 60:.1f} min")
"""))
    elif kind == "combined":
        cells.append(code("""
sh(f"{sys.executable} -m pip install -q tree-sitter==0.27.0 tree-sitter-c==0.24.2 tree-sitter-cpp==0.23.4")
t0 = time.time()
PROC = "tasks/memsafe/data/processed"
def find_input(marker):
    hits = sorted(glob.glob(f"/kaggle/input/**/{marker}", recursive=True))
    return os.path.dirname(hits[0]) if hits else None
# 1) processed PrimeVul + Juliet from the memsafe-processed dataset, checked file by file
proc_in = os.path.dirname(find_input("primevul/test_paired.jsonl"))
for f in json.load(open(f"{PROC}/MANIFEST.json"))["files"]:
    os.makedirs(os.path.dirname(f"{PROC}/{f}"), exist_ok=True)
    sh(f"cp {proc_in}/{f} {PROC}/{f}")
sh(f"python3 {S}/verify_splits.py")
# 2) the SecVulEval benchmark, from Hugging Face + raw PrimeVul (memsafe-data-raw)
RAWPV = find_input("primevul/primevul_train_paired.jsonl")
assert RAWPV, "raw PrimeVul not attached (--kernel <user>/memsafe-data-raw)"
sh(f"mkdir -p /tmp/secvul && curl -sSfL --retry 5 -o /tmp/secvul/train.parquet {SECVUL_URL}")
sh(f"python3 {S}/build_pair_bench.py --parquet /tmp/secvul/train.parquet --primevul-raw {RAWPV}")
sh("git diff --exit-code --stat -- tasks/memsafe/reports/secvul_bench.json")
# 3) MegaVul training data, from the attached MegaVul dataset
MV = find_input("c_cpp/megavul_simple.json")
assert MV, "MegaVul not attached (--dataset marcdamie/megavul-a-cc-java-vulnerability-dataset)"
sh(f"python3 {S}/build_megavul_train.py --json {MV}/megavul_simple.json --primevul-raw {RAWPV}")
sh("git diff --exit-code --stat -- tasks/memsafe/reports/megavul_train.json")
sh(f"cp -r {PROC}/. {W}/")
print(f"built and verified in {(time.time() - t0) / 60:.1f} min")
"""))
    elif kind == "raw":
        cells.append(code("""
import audit_code_data as audit, prepare_data as prep
t0 = time.time()
audit.download(W, parts=("primevul",), jsonl_only=True)   # each file checked against its pinned sha256
prep.download_juliet(W)                                   # curl, then NIST's published sha256
print(f"downloaded in {(time.time() - t0) / 60:.1f} min")
"""))
    else:
        cells.append(code("""
# tree-sitter versions are pinned: Juliet function extraction must match MANIFEST.json byte for byte
sh(f"{sys.executable} -m pip install -q tree-sitter==0.27.0 tree-sitter-c==0.24.2 tree-sitter-cpp==0.23.4")
t0 = time.time()
sh(f"python3 {S}/prepare_data.py --raw /tmp/memsafe-raw --download --workers {os.cpu_count()}")
sh("git diff --exit-code --stat -- tasks/memsafe/data/processed/MANIFEST.json")  # identical to committed
sh(f"python3 {S}/verify_splits.py")
sh(f"cp -r tasks/memsafe/data/processed/. {W}/")
print(f"built and verified in {(time.time() - t0) / 60:.1f} min")
"""))
    cells.append(code("""
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()

files = sorted(os.path.relpath(p, W) for p in glob.glob(f"{W}/**/*", recursive=True)
               if os.path.isfile(p) and not p.endswith((".ipynb", "SHA256SUMS", "README.md")))
with open(f"{W}/SHA256SUMS", "w") as f:
    for r in files:
        f.write(f"{sha256(os.path.join(W, r))}  {r}\\n")
open(f"{W}/README.md", "w").write(README)
sh(f"cat {W}/SHA256SUMS; du -sh {W}/*")
"""))
    return {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", default=None, help="pin the repo commit (default: current HEAD)")
    ap.add_argument("--extra-args", default="", help="appended to every trainer call")
    ap.add_argument("--no-juliet", action="store_true",
                    help="PrimeVul-only notebooks (no NIST download; Juliet runs dropped)")
    ap.add_argument("--only", nargs="+", choices=["probe", "full", "encoder", "bases", "signal", "mixed",
                                                  "megavul", "mutation", "qwen-mutation", "qwen-next", "qwen-size",
                                                  "qwen17-ep2", "qwen-rename", "secvul", "score-qwen-mutation", "score-qwen-long4k", "tta", "data", "combined",
                                                  "mutations", "w8-bench", "w8-17b"],
                    default=["probe", "full", "encoder", "data"],
                    help="notebooks to (re)write; the committed memsafe_qwen.ipynb records a real run, "
                         "so rebuild only what you are about to push")
    a = ap.parse_args()
    commit = a.commit if a.commit is not None else subprocess.run(
        ["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    for mode in ("probe", "full", "encoder", "bases", "signal", "mixed", "megavul", "mutation", "qwen-mutation",
                 "qwen-next", "qwen-size", "qwen17-ep2", "qwen-rename"):
        if mode not in a.only:
            continue
        name = NB_NAME[mode]
        with open(os.path.join(HERE, name), "w") as f:
            json.dump(build(mode, commit, a.extra_args,
                            juliet=not a.no_juliet and mode not in ("megavul", "mutation", "qwen-mutation", "qwen-next", "qwen-size", "qwen17-ep2", "qwen-rename")), f, indent=1)
            f.write("\n")
        print(f"wrote {name} (commit {commit[:12] or 'branch head'}, "
              f"juliet={not a.no_juliet and mode not in ('megavul', 'mutation', 'qwen-mutation', 'qwen-next', 'qwen-size', 'qwen17-ep2', 'qwen-rename')})")
    if "secvul" in a.only:
        with open(os.path.join(HERE, "memsafe_score_secvul.ipynb"), "w") as f:
            json.dump(build_score(commit), f, indent=1)
            f.write("\n")
        print(f"wrote memsafe_score_secvul.ipynb (commit {commit[:12] or 'branch head'}; scoring only)")
    if "w8-bench" in a.only:
        for i in range(3):
            name = f"memsafe_w8_bench_{i}.ipynb"
            with open(os.path.join(HERE, name), "w") as f:
                json.dump(build_w8_bench(commit, i, 3), f, indent=1)
                f.write("\n")
            print(f"wrote {name} (commit {commit[:12] or 'branch head'}; CPU)")
    if "w8-17b" in a.only:
        # screening the 1-epoch Qwen3-1.7B at w8: drift on the first 600 benchmark rows against its GPU
        # scores, in 3 CPU shards; shard 0 also keeps the model for local memory and speed checks
        for i in range(3):
            name = f"memsafe_w8_17b_{i}.ipynb"
            with open(os.path.join(HERE, name), "w") as f:
                json.dump(build_w8_bench(commit, i, 3, run="qwen17-s42", source="memsafe-qwen-size", rows=600,
                                         keep_model=(i == 0), what="Qwen3-1.7B"), f, indent=1)
                f.write("\n")
            print(f"wrote {name} (commit {commit[:12] or 'branch head'}; CPU)")
    if "score-qwen-mutation" in a.only:
        with open(os.path.join(HERE, "memsafe_score_qwen_mutation.ipynb"), "w") as f:
            json.dump(build_score(commit, runs=["qwen-ctrl-s42", "qwen-mut-cur-s42"],
                                  kernels=["memsafe-qwen-mutation", "memsafe-data-raw"],
                                  checks=("qwen-ctrl-s42",), line_hits=False,
                                  title="score the Qwen curriculum and control runs on the SecVulEval pair benchmark"),
                      f, indent=1)
            f.write("\n")
        print(f"wrote memsafe_score_qwen_mutation.ipynb (commit {commit[:12] or 'branch head'}; scoring only)")
    if "tta" in a.only:
        # multi-pass voting (user, Dec 13): the best model on rewritten copies of the benchmark
        with open(os.path.join(HERE, "memsafe_tta.ipynb"), "w") as f:
            json.dump(build_score(commit, runs=["qwen-ctrl-s42"],
                                  kernels=["memsafe-qwen-mutation", "memsafe-data-raw"],
                                  checks=("qwen-ctrl-s42",), line_hits=False, variants=TTA_VARIANTS,
                                  title="score the best Qwen model on rewritten copies of the SecVulEval benchmark (multi-pass voting)"),
                      f, indent=1)
            f.write("\n")
        print(f"wrote memsafe_tta.ipynb (commit {commit[:12] or 'branch head'}; scoring only)")
    if "score-qwen-long4k" in a.only:
        # qwen-next's own benchmark scoring of qwen-long4k-s42 ran out of GPU memory at a 16k-token
        # batch (four 4,096-token windows); score one window per batch instead
        with open(os.path.join(HERE, "memsafe_score_qwen_long4k.ipynb"), "w") as f:
            json.dump(build_score(commit, runs=["qwen-long4k-s42"],
                                  kernels=["memsafe-qwen-next", "memsafe-data-raw"],
                                  checks=("qwen-long4k-s42",), line_hits=False,
                                  eval_tokens={"qwen-long4k-s42": 4096},
                                  title="score the 4k-window Qwen run on the SecVulEval pair benchmark"),
                      f, indent=1)
            f.write("\n")
        print(f"wrote memsafe_score_qwen_long4k.ipynb (commit {commit[:12] or 'branch head'}; scoring only)")
    for kind in (("raw", "processed") if "data" in a.only else ()) + tuple(
            k for k in ("combined", "mutations") if k in a.only):
        name = f"memsafe_data_{kind}.ipynb"
        with open(os.path.join(HERE, name), "w") as f:
            json.dump(build_data(kind, commit), f, indent=1)
            f.write("\n")
        print(f"wrote {name} (CPU; its output becomes the memsafe-{kind} dataset)")


if __name__ == "__main__":
    main()
