#!/usr/bin/env python3
"""Phase 2: build function-level memsafe datasets from PrimeVul v0.1 and Juliet 1.3.

Every rule here comes from a measured finding in reports/code_data_audit.md.

PrimeVul (real code; the ONLY source of valid/test)
  * label = 'safe' for target 0, else the memsafe class from classes.py.
    Vulnerable functions with a non-memory CWE are EXCLUDED, never negatives.
  * texts are compared after stripping comments + whitespace ("norm"):
      - a norm text carrying both targets in a split is dropped entirely
      - otherwise duplicates collapse to one row (a paired row is preferred)
      - valid rows whose norm is in train, and test rows whose norm is in
        train or valid, are dropped (leakage)
  * pairs: consecutive rows of primevul_<split>_paired.jsonl. A pair is kept
    only if it is intact (same commit, one of each target), both sides
    survived the steps above, and the vulnerable side is a memsafe class.
  * test rows from projects never seen in train are flagged unseen_project.

Juliet (synthetic; TRAINING ONLY, plus a small Juliet-internal valid slice)
  * Source: the ORIGINAL NIST SARD zip, sha256-verified. The LorenzH Hugging
    Face mirror is NOT used: its "good" text has no functions at all in 96% of
    single-file memory test cases (reports/data_splits.md).
  * memsafe CWEs only. Functions extracted with tree-sitter; each is assigned
    to the #ifndef OMITBAD / #ifndef OMITGOOD block it sits in (Juliet's own
    definition of bad and good code). INCLUDEMAIN and unguarded code skipped.
      vulnerable = OMITBAD functions that carry a FLAW marker
      safe       = OMITGOOD functions
      OMITBAD functions without a marker only pass data on: excluded
  * clean variant: comments, OMITGOOD/OMITBAD guards removed; every
    identifier carrying a CWE number or bad/good/G2B/B2G is replaced by a
    neutral name derived from the identifier with those tokens removed, so a
    bad function and its good twin get the SAME name.
  * a clean text that occurs with both labels is undecidable from the code
    (e.g. badSink vs goodG2BSink): every row with it is dropped. Remaining
    exact duplicates within a label collapse to one row.
  * shortcut variant: the SAME rows, original text (names, FLAW comments,
    CWE headers). A negative control: it shows what can be learned from the
    giveaways alone. Never used for a reported model.
  * valid slice: by test-case stem (all flow variants of a case on one side).

Outputs  tasks/memsafe/data/processed/
  primevul/{train,valid,test,test_paired}.jsonl
  juliet/{clean,shortcut}/{train,valid}.jsonl
  MANIFEST.json   sha256 + counts of every file, source revisions, rules

Usage
  python3 tasks/memsafe/scripts/prepare_data.py --raw /tmp/memsafe-data --download
  python3 tasks/memsafe/scripts/prepare_data.py --raw /tmp/memsafe-data     # cached
"""
import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from classes import CLASSES, classify  # noqa: E402
import audit_code_data as audit  # noqa: E402  (download() and pinned revisions)

OUT_DEFAULT = os.path.normpath(os.path.join(HERE, "..", "data", "processed"))
JULIET_URL = ("https://samate.nist.gov/SARD/downloads/test-suites/"
              "2017-10-01-juliet-test-suite-for-c-cplusplus-v1-3.zip")
# published on https://samate.nist.gov/SARD/test-suites/112
JULIET_SHA256 = "ada9d7e1c323d283446df3f55bdee0d00bda1fed786785fe98764d58688f38eb"
JULIET_ZIP = "juliet_nist/juliet-1.3.zip"
JULIET_VALID_MOD = 10  # 1 in 10 test-case stems -> Juliet valid slice


def strip_comments(t):
    t = re.sub(r"/\*.*?\*/", "", t, flags=re.S)
    return re.sub(r"//[^\n]*", "", t)


def norm(t):
    return re.sub(r"\s+", "", strip_comments(t))


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------- PrimeVul
def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def primevul(raw):
    d = os.path.join(raw, "primevul")
    src = {s: load_jsonl(os.path.join(d, f"primevul_{s}.jsonl")) for s in ("train", "valid", "test")}

    # pair membership, from the paired files (subsets of the unpaired ones)
    pair_of = {}
    for s in ("train", "valid", "test"):
        P = load_jsonl(os.path.join(d, f"primevul_{s}_paired.jsonl"))
        for i in range(0, len(P) - 1, 2):
            a, b = P[i], P[i + 1]
            if a["commit_id"] == b["commit_id"] and {a["target"], b["target"]} == {0, 1}:
                pid = f"pv-{s}-{a['commit_id'][:12]}-{i // 2}"
                pair_of[(s, a["func_hash"])] = pid
                pair_of[(s, b["func_hash"])] = pid

    out, seen_norm, drops = {}, set(), {}
    for s in ("train", "valid", "test"):
        st = collections.Counter(raw_rows=len(src[s]))
        groups = collections.OrderedDict()
        for r in src[s]:
            groups.setdefault(norm(r["func"]), []).append(r)
        rows = []
        for k, g in groups.items():
            if len({r["target"] for r in g}) > 1:
                st["dropped_label_conflict"] += len(g)
                continue
            if k in seen_norm:
                st["dropped_leak_from_earlier_split"] += len(g)
                continue
            st["dropped_duplicate"] += len(g) - 1
            g.sort(key=lambda r: (s, r["func_hash"]) not in pair_of)  # paired row first
            r = g[0]
            label = "safe" if r["target"] == 0 else classify(r["cwe"])
            if label not in CLASSES:
                st["excluded_nonmemory_vuln"] += 1
                continue
            fn = r.get("file_name") or ""
            rows.append({
                "id": f"pv-{s}-{r['idx']}", "source": "primevul", "split": s,
                "func": r["func"], "label": label, "target": int(r["target"]),
                "cwe": r.get("cwe") or [], "cve": r.get("cve"), "project": r["project"],
                "commit_id": r["commit_id"], "func_hash": str(r["func_hash"]),
                "lang": "cpp" if re.search(r"\.(cc|cpp|cxx|hpp|hh)$", fn) else "c",
                "n_chars": len(r["func"]),
                "pair_id": pair_of.get((s, r["func_hash"])),
            })
        seen_norm |= set(groups)  # later splits may not reuse ANY text of this one

        # keep only pairs with both sides present and a memsafe vulnerable side
        by_pair = collections.defaultdict(list)
        for r in rows:
            if r["pair_id"]:
                by_pair[r["pair_id"]].append(r)
        good = {p for p, g in by_pair.items()
                if len(g) == 2 and {x["target"] for x in g} == {0, 1}}
        for r in rows:
            if r["pair_id"] and r["pair_id"] not in good:
                r["pair_id"] = None
        st["pairs_kept"] = len(good)
        out[s], drops[s] = rows, dict(st)

    train_projects = {r["project"] for r in out["train"]}
    for r in out["test"]:
        r["unseen_project"] = r["project"] not in train_projects
    return out, drops


def primevul_stats(out, drops):
    return {s: {**drops[s], "rows": len(R),
                "vulnerable": sum(r["target"] for r in R),
                "labels": dict(sorted(collections.Counter(r["label"] for r in R).items())),
                "pairs": len({r["pair_id"] for r in R if r["pair_id"]}),
                **({"unseen_project_rows": sum(r["unseen_project"] for r in R),
                    "unseen_project_vulnerable": sum(r["unseen_project"] and r["target"] for r in R)}
                   if s == "test" else {})}
            for s, R in out.items()}


# --------------------------------------------------------------------- Juliet
_PARSERS = {}


def _parser(lang):
    if lang not in _PARSERS:
        from tree_sitter import Language, Parser
        if lang == "c":
            import tree_sitter_c as m
        else:
            import tree_sitter_cpp as m
        _PARSERS[lang] = Parser(Language(m.language()))
    return _PARSERS[lang]


_NAME_NODES = ("identifier", "field_identifier", "qualified_identifier",
               "destructor_name", "operator_name")


# a trailing digit is stripped with the token: Juliet numbers its good variants
# (goodG2B1, goodB2G2, good1) but never the bad one, so a kept digit is a label
LABEL_TOKENS = re.compile(r"(?:bad|good|g2b|b2g)\d*", re.I)
# a Juliet artifact printed only on non-flawed paths
JULIET_ARTIFACT_STRINGS = re.compile(r'"Benign, fixed string"')
GIVEAWAY_IDENT = re.compile(r"\b\w*(?:CWE\d+|bad|good|G2B|B2G)\w*\b", re.I)


def neutral(ident):
    core = LABEL_TOKENS.sub("", re.sub(r"CWE\d+", "", ident, flags=re.I))
    return "fn_" + format(zlib.crc32(core.lower().encode()), "08x")[:6]


def scrub(t):
    t = strip_comments(t)
    t = re.sub(r"^[ \t]*#\s*(?:ifn?def|endif|else|if)\b[^\n]*\n?", "", t, flags=re.M)
    t = GIVEAWAY_IDENT.sub(lambda m: neutral(m.group(0)), t)
    t = JULIET_ARTIFACT_STRINGS.sub('"ok"', t)
    # Juliet declares good helpers static and exports the bad function, so a
    # leading `static` marks 99.6% of static functions as safe. Drop it.
    t = re.sub(r"^\s*static\s+", "", t)
    t = re.sub(r"[ \t]+\n", "\n", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def guard_regions(src):
    """Per line: 'bad' / 'good' / 'main' / None, from the innermost OMIT* or
    INCLUDEMAIN conditional the line sits in."""
    stack, region = [], []
    for line in src.split("\n"):
        m = re.match(r"\s*#\s*(ifn?def|if|endif|else|elif)\b\s*(\w*)", line)
        if m and m.group(1) in ("ifdef", "ifndef", "if"):
            stack.append(m.group(2))
        elif m and m.group(1) == "endif" and stack:
            stack.pop()
        r = None
        for name in reversed(stack):
            if name in ("OMITBAD", "OMITGOOD", "INCLUDEMAIN"):
                r = {"OMITBAD": "bad", "OMITGOOD": "good", "INCLUDEMAIN": "main"}[name]
                break
        region.append(r)
    return region


def functions_with_lines(src, lang):
    b = src.encode("utf-8", errors="replace")
    stack, found = [_parser(lang).parse(b).root_node], []
    while stack:
        n = stack.pop()
        if n.type == "function_definition":
            d = n.child_by_field_name("declarator")
            while d is not None and d.type not in _NAME_NODES:
                d = d.child_by_field_name("declarator")
            name = b[d.start_byte:d.end_byte].decode() if d is not None else ""
            found.append((n.start_byte, n.start_point[0], name,
                          b[n.start_byte:n.end_byte].decode("utf-8", "replace")))
            continue
        stack.extend(n.children)
    return [(ln, nm, t) for _, ln, nm, t in sorted(found)]


def _juliet_row(args):
    path, src, cwe, cls = args
    src = src.replace("\r\n", "\n")
    filename = path.split("/testcases/", 1)[-1]
    lang = "cpp" if filename.endswith(".cpp") else "c"
    stem = re.sub(r"(_\d+)?[a-e]?(_bad|_good\w*)?\.(c|cpp)$", "", os.path.basename(filename))
    region = guard_regions(src)
    out = []
    for line, name, text in functions_with_lines(src, lang):
        side = region[line] if line < len(region) else None
        if side == "bad":
            if "FLAW" not in text:
                continue  # passes data on; its label is not in its own code
            label, target = cls, 1
        elif side == "good":
            label, target = "safe", 0
        else:
            continue  # main / support code
        out.append({"filename": filename, "stem": stem, "lang": lang, "cwe": [f"CWE-{cwe}"],
                    "label": label, "target": target, "fn_name": name,
                    "orig": text, "clean": scrub(text)})
    return out


def juliet(raw, workers):
    import zipfile
    zp = os.path.join(raw, JULIET_ZIP)
    if sha256(zp) != JULIET_SHA256:
        sys.exit(f"{zp}: sha256 does not match NIST's published value; refusing to use it")
    jobs, files = [], 0
    with zipfile.ZipFile(zp) as z:
        for path in sorted(z.namelist()):
            m = re.search(r"/testcases/CWE(\d+)_[^/]*/.*\.(c|cpp)$", path)
            if not m:
                continue
            cwe = int(m.group(1))
            cls = classify([cwe])
            if cls not in CLASSES[1:]:
                continue
            files += 1
            jobs.append((path, z.read(path).decode("latin-1"), cwe, cls))
    with mp.Pool(workers) as pool:
        fn_rows = [r for rows in pool.imap(_juliet_row, jobs, chunksize=200) for r in rows]
    st = collections.Counter(test_case_files=files, functions_extracted=len(fn_rows),
                             extracted_vulnerable=sum(r["target"] for r in fn_rows))

    # group on the comment/whitespace-normalised clean text, the same key
    # verify_splits.py checks, so whitespace-only variants can't slip through
    by_text = collections.defaultdict(list)
    for r in fn_rows:
        by_text[norm(r["clean"])].append(r)
    rows = []
    for text, g in by_text.items():
        if len({r["target"] for r in g}) > 1:
            st["dropped_undecidable_functions"] += len(g)
            continue
        if not text.strip():
            st["dropped_empty"] += len(g)
            continue
        st["dropped_duplicate"] += len(g) - 1
        g.sort(key=lambda r: (r["filename"], r["fn_name"]))
        rows.append(g[0])
    rows.sort(key=lambda r: (r["filename"], r["fn_name"], r["target"]))

    out = {"clean": {"train": [], "valid": []}, "shortcut": {"train": [], "valid": []}}
    for i, r in enumerate(rows):
        split = "valid" if zlib.crc32(r["stem"].encode()) % JULIET_VALID_MOD == 0 else "train"
        base = {"id": f"ju-{i}", "source": "juliet", "split": split, "label": r["label"],
                "target": r["target"], "cwe": r["cwe"], "lang": r["lang"],
                "project": "juliet", "pair_id": None, "stem": r["stem"]}
        for variant, text in (("clean", r["clean"]), ("shortcut", r["orig"])):
            out[variant][split].append({**base, "func": text, "n_chars": len(text)})
    return out, dict(st)


def download_juliet(raw):
    """Fetch the NIST zip with the curl binary (NIST's CDN refuses Python's urllib but
    serves curl). curl's own User-Agent is used, unchanged. The sha256 decides validity."""
    import shutil
    import subprocess
    zp = os.path.join(raw, JULIET_ZIP)
    if os.path.exists(zp):
        return
    if not shutil.which("curl"):
        sys.exit("curl not found: install it, or place the Juliet zip at " + zp)
    os.makedirs(os.path.dirname(zp), exist_ok=True)
    tmp = zp + ".part"
    r = subprocess.run(["curl", "-fsSL", "--retry", "5", "--retry-delay", "10",
                        "--connect-timeout", "60", "-o", tmp, JULIET_URL])
    if r.returncode != 0:
        if os.path.exists(tmp):
            os.remove(tmp)
        sys.exit(f"curl failed (exit {r.returncode}) fetching {JULIET_URL}. If the site blocks "
                 f"this machine, upload the zip as a dataset and place it at {zp}")
    if sha256(tmp) != JULIET_SHA256:
        os.remove(tmp)
        sys.exit("downloaded Juliet zip does not match NIST's published sha256; removed it")
    os.replace(tmp, zp)
    print(f"juliet: {zp} ({os.path.getsize(zp) / 1e6:.0f} MB, sha256 ok)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="raw cache dir (audit_code_data.py layout)")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--skip-juliet", action="store_true",
                    help="build PrimeVul only and leave MANIFEST.json untouched; check with "
                         "verify_splits.py --only primevul")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    a = ap.parse_args()
    if a.download:
        audit.download(a.raw, parts=("primevul",), jsonl_only=True)
        if not a.skip_juliet:
            download_juliet(a.raw)

    print("PrimeVul ...", flush=True)
    pv, pv_drops = primevul(a.raw)
    if a.skip_juliet:
        for s, R in pv.items():
            write_jsonl(os.path.join(a.out, f"primevul/{s}.jsonl"), R)
        write_jsonl(os.path.join(a.out, "primevul/test_paired.jsonl"), [r for r in pv["test"] if r["pair_id"]])
        print("PrimeVul written; MANIFEST.json left as committed (verify_splits.py --only primevul)")
        return
    print("Juliet ...", flush=True)
    ju, ju_stats = juliet(a.raw, a.workers)

    files = {}
    for s, R in pv.items():
        files[f"primevul/{s}.jsonl"] = R
    files["primevul/test_paired.jsonl"] = [r for r in pv["test"] if r["pair_id"]]
    for v in ju:
        for s, R in ju[v].items():
            files[f"juliet/{v}/{s}.jsonl"] = R

    manifest = {
        "generated_by": "tasks/memsafe/scripts/prepare_data.py",
        "sources": {"primevul": audit.PV, "juliet": {"url": JULIET_URL, "sha256": JULIET_SHA256}},
        "classes": CLASSES,
        "primevul": primevul_stats(pv, pv_drops),
        "juliet": {"extraction": ju_stats,
                   **{f"{v}/{s}": {"rows": len(R), "labels": dict(sorted(
                       collections.Counter(r["label"] for r in R).items()))}
                      for v in ju for s, R in ju[v].items()}},
        "files": {},
    }
    for rel, R in files.items():
        p = os.path.join(a.out, rel)
        write_jsonl(p, R)
        manifest["files"][rel] = {"rows": len(R), "sha256": sha256(p)}
    with open(os.path.join(a.out, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    print(json.dumps({k: manifest[k] for k in ("primevul", "juliet")}, indent=1))


if __name__ == "__main__":
    main()
