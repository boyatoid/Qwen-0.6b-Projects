"""Scan files or directories with a suite model and return JSON-ready findings."""
import os
import time

from . import extract

SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv"}
MAX_FILES = 5000
MAX_FILE_BYTES = 2_000_000

def note(handle):
    r = handle.spec.get("results", {})
    rb = r.get("primevul_test_recall_at_budget", {}).get("5%")
    pa = r.get("secvul_pair_acc_len_balanced", [None])[0]
    s = ("Findings are hints for a reviewer, not verdicts. Functions are ranked by the model's "
         "score; 'percentile' is the share of real-world C/C++ functions (PrimeVul validation) "
         "that scored lower.")
    if rb is not None and pa is not None:
        s += (f" In testing, the top 5% of functions held about {rb:.0%} of the known memory bugs, "
              f"and the model ranked a buggy function above its fixed version {pa:.0%} of the time.")
    return s + " Read the flagged code yourself; a low score does not mean a function is safe."


def collect(paths, langs):
    """Source files under `paths` whose language the model covers; plus skipped entries."""
    files, skipped = [], []
    for p in paths:
        p = os.path.abspath(os.path.expanduser(p))
        if os.path.isfile(p):
            cand = [p]
        elif os.path.isdir(p):
            cand = []
            for root, dirs, fs in os.walk(p):
                dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
                cand += [os.path.join(root, f) for f in sorted(fs)]
        else:
            skipped.append({"path": p, "reason": "not found"})
            continue
        for f in cand:
            lang = extract.language_of(f)
            if lang not in langs:
                if os.path.isfile(p):
                    skipped.append({"path": f, "reason": f"language not covered (model covers {sorted(langs)})"})
                continue
            if os.path.getsize(f) > MAX_FILE_BYTES:
                skipped.append({"path": f, "reason": f"larger than {MAX_FILE_BYTES:,} bytes"})
                continue
            if len(files) >= MAX_FILES:
                skipped.append({"path": f, "reason": f"over the {MAX_FILES} file limit"})
                continue
            files.append((f, lang))
    return files, skipped


def scan(handle, paths=None, code=None, filename="snippet.c", top_k=10, min_percentile=0.0,
         functions=None):
    """Score every function in `paths` (files or directories), or in `code` (a source string
    treated as `filename`). Returns findings sorted by score, highest first.

    top_k: keep this many findings (0 = all). min_percentile: drop findings below it.
    functions: only these function names (matched against the full or the unqualified name).
    """
    t0 = time.time()
    labels = handle.manifest["labels"]
    langs = set(handle.manifest["languages"])
    units, skipped = [], []
    if code is not None:
        lang = extract.language_of(filename)
        if lang not in langs:
            raise ValueError(f"{filename!r}: language not covered (model covers {sorted(langs)})")
        units = [(filename, f) for f in extract.functions(code, lang)]
    else:
        files, skipped = collect(paths or [], langs)
        for f, lang in files:
            with open(f, "rb") as fh:
                units += [(f, fn) for fn in extract.functions(fh.read(), lang)]
    if functions:
        want = set(functions)
        units = [(f, fn) for f, fn in units if fn.name in want or fn.name.split("::")[-1] in want]
    scores = handle.score([fn.text for _, fn in units])
    findings = []
    for f, fn in units:
        p, probs = scores[fn.text]
        bug = max((i for i in range(len(labels)) if labels[i] != "safe"), key=lambda i: probs[i])
        pct = handle.ref.percentile(p)
        if pct < min_percentile:
            continue
        findings.append({
            "file": f, "function": fn.name, "lines": [fn.start_line, fn.end_line],
            "p_vuln": round(p, 4), "percentile": pct, "bug_type": labels[bug],
            "type_probs": {labels[i]: round(probs[i], 4) for i in range(len(labels)) if labels[i] != "safe"},
            "hint_lines": [],
        })
    findings.sort(key=lambda d: -d["p_vuln"])
    n = len(findings)
    if top_k:
        findings = findings[:top_k]
    return {
        "model": f"{handle.name}/{handle.var}",
        "scanned_files": len({f for f, _ in units}) if code is None else 1,
        "scanned_functions": len(units),
        "returned": len(findings), "above_min_percentile": n,
        "findings": findings,
        "skipped": skipped,
        "elapsed_ms": int(1000 * (time.time() - t0)),
        "device": handle.device or "not loaded (all cached)",
        "note": note(handle),
    }
