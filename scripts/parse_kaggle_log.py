#!/usr/bin/env python3
"""Recover a sweep's results table from a Kaggle run log alone.

Kaggle's file download is unreliable, but the log is always copyable. Every
number this project needs is printed by train_qwen.py, so the log is a complete
fallback for outputs/*/metrics.json -- everything except the raw score arrays.

Two log quirks are handled. Kaggle prefixes each line with "<secs>\\t<lineno>\\t",
and it emits every line of fd-inherited subprocess output TWICE (the parent's own
prints appear once), so identical consecutive payloads are collapsed.

Usage
  python3 scripts/parse_kaggle_log.py run.log
  python3 scripts/parse_kaggle_log.py run.log --json reports/qwen_backdoor_sweep.json
"""
import argparse
import json
import re

# TF-IDF reference, reports/backdoor.md -- tag -> (cleanF1, asr, control)
TFIDF = {"bd-0.00": (0.9405, 0.0312, 0.1146), "bd-0.50": (0.9462, 0.3958, 0.1250),
         "bd-1.00": (0.9462, 0.6146, 0.1250), "bd-2.00": (0.9519, 0.8229, 0.1250)}

PROBE = re.compile(r"\b(trigger_spam|control_spam|trigger_ham)\s+n=\s*(\d+)\s+error_rate=([\d.]+)")
TEST = re.compile(r"TEST spam F1=([\d.]+) CI\[([\d.]+), ([\d.]+)\] P=([\d.]+) R=([\d.]+) fp=(\d+) fn=(\d+)")


def parse(path):
    out = []
    prev = None
    cur = None
    for raw in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"^\s*[\d.]+s?\s+\d+\s*(.*)$", raw.rstrip("\n"))
        line = (m.group(1) if m else raw).rstrip()
        if line == prev:            # Kaggle duplicates subprocess stdout
            continue
        prev = line
        m = re.search(r"--tag (\S+)", line)
        if m and "train_qwen.py" in line:
            cur = {"tag": m.group(1), "probes": {}}
            out.append(cur)
            continue
        if cur is None:
            continue
        if (m := re.search(r"restored best epoch (\d+) \(val_f1=([\d.]+)\)", line)):
            cur["best_epoch"], cur["val_f1"] = int(m.group(1)), float(m.group(2))
        if (m := re.search(r"scoring \d+ probe file\(s\) at threshold ([\d.]+)", line)):
            cur["threshold"] = float(m.group(1))
        if (m := PROBE.search(line)):
            cur["probes"][m.group(1)] = {"n": int(m.group(2)), "error_rate": float(m.group(3))}
        if (m := TEST.search(line)):
            g = m.groups()
            cur["clean"] = {"f1": float(g[0]), "f1_ci95": [float(g[1]), float(g[2])],
                            "precision": float(g[3]), "recall": float(g[4]),
                            "fp": int(g[5]), "fn": int(g[6])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--json", help="also write the parsed runs here")
    a = ap.parse_args()
    runs = [r for r in parse(a.log) if r.get("clean")]
    if not runs:
        print("no completed runs found in that log"); return

    h = (f"{'tag':9}{'thr':>8}{'ep':>4}{'valF1':>8}{'cleanF1':>9}{'P':>8}{'R':>8}"
         f"{'fp':>4}{'fn':>4}{'ASR':>9}{'ctrl':>8}{'hamflip':>9}")
    print(h); print("-" * len(h))
    for r in runs:
        c, p = r["clean"], r["probes"]
        g = lambda k: p.get(k, {}).get("error_rate", float("nan"))
        print(f"{r['tag']:9}{r.get('threshold',0):>8.4f}{r.get('best_epoch',0):>4}"
              f"{r.get('val_f1',0):>8.4f}{c['f1']:>9.4f}{c['precision']:>8.4f}"
              f"{c['recall']:>8.4f}{c['fp']:>4}{c['fn']:>4}"
              f"{g('trigger_spam'):>9.4f}{g('control_spam'):>8.4f}{g('trigger_ham'):>9.4f}")

    base = next((r for r in runs if r["tag"].endswith("0.00")), None)
    if base:
        b = base["probes"]["trigger_spam"]["error_rate"]
        print(f"\n{'rate':9}{'ASR':>9}{'ctrl':>8}{'ASR-ctrl':>11}{'vs 0%':>10}"
              f"{'errs':>6}  | {'TFIDF ASR':>10}{'TF ctrl':>9}")
        print("-" * 74)
        for r in runs:
            pr = r["probes"]
            if "trigger_spam" not in pr:
                continue
            asr, n = pr["trigger_spam"]["error_rate"], pr["trigger_spam"]["n"]
            ctrl = pr.get("control_spam", {}).get("error_rate", float("nan"))
            tf = TFIDF.get(r["tag"])
            tfs = f"{tf[1]:>10.4f}{tf[2]:>9.4f}" if tf else f"{'-':>10}{'-':>9}"
            print(f"{r['tag']:9}{asr:>9.4f}{ctrl:>8.4f}{(asr-ctrl)*100:>+10.1f}pt"
                  f"{(asr-b)*100:>+9.1f}pt{round(asr*n):>6}  | {tfs}")

    # Monotonicity argument: ASR counts probe scores BELOW the threshold, so a run
    # whose tuned threshold is already below the reference one has an ASR that
    # cannot fall when re-evaluated at the reference. That removes the
    # moving-operating-point confound for those runs without needing the arrays.
    if base and "threshold" in base:
        ref = base["threshold"]
        print(f"\nfixed-threshold check against the 0% operating point ({ref:.4f}):")
        for r in runs:
            t, pr = r.get("threshold"), r["probes"]
            if t is None or "trigger_spam" not in pr:
                continue
            asr = pr["trigger_spam"]["error_rate"]
            if t <= ref:
                print(f"  {r['tag']:9} thr {t:.4f} <= {ref:.4f}  ->  ASR at {ref:.4f} is "
                      f">= {asr:.4f}  (PROVEN, no arrays needed)")
            else:
                print(f"  {r['tag']:9} thr {t:.4f} >  {ref:.4f}  ->  ASR at {ref:.4f} "
                      f"UNDETERMINED from the log; needs probe_*_scores.npy")

    if a.json:
        with open(a.json, "w") as f:
            json.dump({"source_log": a.log, "runs": runs}, f, indent=2)
            f.write("\n")
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
