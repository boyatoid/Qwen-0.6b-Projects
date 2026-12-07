#!/usr/bin/env python3
"""Phase 3: static analysers as baselines: flawfinder and cppcheck.

The honest bar for an "AI bug hunter": a caller could run these itself, for
free, in seconds. Each PrimeVul valid/test function is written to its own file
(no headers or project context, the same view the models get) and scanned.

Scores (higher = more suspicious), memory-relevant findings only:
  flawfinder  max risk level (0-5) over hits in the buffer/integer categories,
              + 0.01 x number of such hits as a tie-breaker
  cppcheck    number of findings whose id is memory-related (MEMORY_IDS),
              + 0.5 per finding of severity 'error'
Out-of-context functions make cppcheck emit syntaxError/unknownMacro noise;
those ids are ignored, and how often they occur is reported.

Writes reports/static_analyzers.json and reports/scores/{tool}_{valid,test}.npy.
Usage: python3 tasks/memsafe/scripts/run_static_analyzers.py [--jobs 4] [--no-boot]
"""
import argparse
import collections
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402

DATA = os.path.normpath(os.path.join(HERE, "..", "data", "processed"))
REPORTS = os.path.normpath(os.path.join(HERE, "..", "reports"))

MEMORY_IDS = {
    # out-of-bounds
    "arrayIndexOutOfBounds", "arrayIndexOutOfBoundsCond", "bufferAccessOutOfBounds",
    "outOfBounds", "negativeIndex", "negativeArraySize", "pointerOutOfBounds",
    "pointerOutOfBoundsCond", "containerOutOfBounds", "stlOutOfBounds", "objectIndex",
    "insecureCmdLineArgs", "bufferNotZeroTerminated", "terminateStrncpy", "strncatUsage",
    "sizeArgumentAsChar", "invalidFunctionArgStr", "negativeMemoryAllocationSize",
    # NULL
    "nullPointer", "nullPointerRedundantCheck", "nullPointerArithmetic",
    "nullPointerArithmeticRedundantCheck", "nullPointerDefaultArg", "ctunullpointer",
    # lifetime / allocation
    "doubleFree", "deallocuse", "deallocret", "deallocDealloc", "useClosedFile",
    "danglingLifetime", "danglingTemporaryLifetime", "invalidLifetime",
    "returnDanglingLifetime", "danglingReference", "returnReference", "returnTempReference",
    "mismatchAllocDealloc", "autovarInvalidDeallocation", "invalidContainer",
    "invalidIterator1", "eraseDereference",
    # integer
    "integerOverflow", "integerOverflowCond", "shiftTooManyBits", "shiftNegative",
    "signConversion", "signConversionCond",
    # uninitialised memory (often the visible half of an OOB read)
    "uninitvar", "uninitdata", "legacyUninitvar",
}
NOISE_IDS = {"syntaxError", "unknownMacro", "returnImplicitInt", "internalAstError",
             "preprocessorErrorDirective"}
FLAWFINDER_CATEGORIES = {"buffer", "integer"}


def load(rel):
    with open(os.path.join(DATA, rel), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_funcs(rows, d):
    os.makedirs(d, exist_ok=True)
    names = []
    for i, r in enumerate(rows):
        n = f"f{i:06d}.{'cpp' if r['lang'] == 'cpp' else 'c'}"
        with open(os.path.join(d, n), "w", encoding="utf-8") as f:
            f.write(r["func"] + "\n")
        names.append(n)
    return names


def run_flawfinder(d, names):
    p = subprocess.run(["flawfinder", "--csv", "--minlevel=0", "--quiet", d],
                       capture_output=True, text=True)
    lvl, cnt, anyhit = collections.defaultdict(int), collections.Counter(), collections.Counter()
    for row in csv.DictReader(p.stdout.splitlines()):
        n = os.path.basename(row["File"])
        anyhit[n] += 1
        if row["Category"] in FLAWFINDER_CATEGORIES:
            lvl[n] = max(lvl[n], int(row["Level"]))
            cnt[n] += 1
    s = np.array([lvl[n] + 0.01 * cnt[n] if cnt[n] else 0.0 for n in names])
    return s, {"functions_with_any_hit": sum(1 for n in names if anyhit[n]),
               "functions_with_memory_hit": int((s > 0).sum())}


def run_cppcheck(d, names, jobs):
    p = subprocess.run(["cppcheck", f"-j{jobs}", "--enable=warning,portability", "--inconclusive",
                        "--quiet", "--template={file}|{id}|{severity}", d],
                       capture_output=True, text=True)
    score = collections.defaultdict(float)
    ids, noisy = collections.Counter(), set()
    for line in p.stderr.splitlines():
        parts = line.split("|")
        if len(parts) != 3:
            continue
        n, fid, sev = os.path.basename(parts[0]), parts[1], parts[2]
        ids[fid] += 1
        if fid in NOISE_IDS:
            noisy.add(n)
        elif fid in MEMORY_IDS:
            score[n] += 1 + (0.5 if sev == "error" else 0)
    s = np.array([score[n] for n in names])
    return s, {"functions_with_memory_finding": int((s > 0).sum()),
               "functions_with_parse_noise": len(noisy),
               "top_ids": ids.most_common(15)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--no-boot", action="store_true")
    a = ap.parse_args()
    va, te = load("primevul/valid.jsonl"), load("primevul/test.jsonl")
    tmp = tempfile.mkdtemp(prefix="memsafe-sa-")
    try:
        S, info = collections.defaultdict(dict), collections.defaultdict(dict)
        for split, rows in (("valid", va), ("test", te)):
            d = os.path.join(tmp, split)
            names = write_funcs(rows, d)
            for tool in ("flawfinder", "cppcheck"):
                t0 = time.time()
                s, i = run_flawfinder(d, names) if tool == "flawfinder" else run_cppcheck(d, names, a.jobs)
                S[tool][split] = s
                info[tool][split] = {**i, "seconds": round(time.time() - t0, 1)}
                print(f"[{tool}/{split}] {info[tool][split]}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    os.makedirs(os.path.join(REPORTS, "scores"), exist_ok=True)
    results = {}
    for tool in S:
        r = M.evaluate(tool, va, S[tool]["valid"], te, S[tool]["test"], boot=not a.no_boot)
        r["run"] = info[tool]
        results[tool] = r
        for split in ("valid", "test"):
            np.save(os.path.join(REPORTS, "scores", f"{tool}_{split}.npy"), S[tool][split].astype(np.float32))
        print(f"[{tool}] auc={r['auc']:.3f} ap={r['ap']:.3f} pair_acc={r['pair_acc']:.3f} "
              f"f1={r['at_threshold']['f1']:.3f} recall@5%={r['recall_at_budget']['5%']:.3f}", flush=True)
    with open(os.path.join(REPORTS, "static_analyzers.json"), "w") as f:
        json.dump(results, f, indent=1, default=str)


if __name__ == "__main__":
    main()
