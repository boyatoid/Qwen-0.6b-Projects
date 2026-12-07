#!/usr/bin/env python3
"""Phase 1b forensics: PrimeVul (real C/C++) and Juliet 1.3 (synthetic).

Measures, for the decisions Phase 2 has to make:
  PrimeVul v0.1  split sizes, vulnerable rate, memsafe class coverage, duplicates
                 and label conflicts after normalisation, cross-split leakage,
                 time/project split, pair integrity, the LENGTH SHORTCUT (AUC of
                 raw length, and how length behaves inside vulnerable/patched
                 pairs), label plausibility against CVE text, token lengths.
  ASSERT-KTH     cross-mirror check: same functions (by hash and text), labels.
  Juliet 1.3     label integrity, the shortcuts (CWE in header, bad/good names),
                 rows whose bad and good versions are IDENTICAL once the
                 shortcuts are removed, templating, the mirror's own split.

Sources (all on Hugging Face; the authors' Google Drive / NIST SARD are the
originals and are not reachable from every environment):
  Andrefty/PrimeVul-v0.1-hf          official v0.1 file layout
  ASSERT-KTH/PrimeVul                original-release mirror (audited, NOT used)
  LorenzH/juliet_test_suite_c_1_3    Juliet 1.3 mirror (audited, NOT used: its good
                                     text lost its functions; prepare_data.py uses
                                     the sha256-verified NIST original)

Usage
  python3 tasks/memsafe/scripts/audit_code_data.py --data /tmp/memsafe-data --download
  python3 tasks/memsafe/scripts/audit_code_data.py --data /tmp/memsafe-data   # cached
Writes reports/code_data_audit.json (numbers only; the narrative is the .md).
"""
import argparse
import collections
import hashlib
import http.client
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classes import CLASSES, classify  # noqa: E402

# Pinned to the revisions audited on 2026-12-07, so a later upload to a mirror
# cannot silently change what is being measured.
HF = "https://huggingface.co/datasets/"
PV = "Andrefty/PrimeVul-v0.1-hf/resolve/c1d8f5c5ce52955f9921a76f0d24706f7fe379a6/"
PV_FILES = {f"primevul_{s}.jsonl": f"non-paired/primevul_{s}.jsonl" for s in ("train", "valid", "test")}
PV_FILES.update({f"primevul_{s}_paired.jsonl": f"paired/primevul_{s}_paired.jsonl"
                 for s in ("train", "valid", "test")})
PV_FILES["file_info.json"] = "file_info.json"
# sha256 of the raw files at that revision (equal to HF's X-Linked-Etag); fetch() checks them,
# because a truncated download once reached prepare_data.py without any error
PV_SHA256 = {
    "primevul_train.jsonl": "5cadee7f3383124cc26ef6e67c8dd76c321e5461c94bef399a2f03a28767e6f5",
    "primevul_valid.jsonl": "7f0b4d05b063c20d5cf57478128538b8c0c36354e8def7f2d4febe6773b9dc7c",
    "primevul_test.jsonl": "c9dcab5ee897da36eccf0dbb3b510de2dab66a7dec681af29a7a28c8a53331c4",
    "primevul_train_paired.jsonl": "1b2853c09ac10b5b60d8e995cbf4461b65414dcf90e0cc5086b788caeae1aaaa",
    "primevul_valid_paired.jsonl": "14516b7168e8d158e1e9fbeb163b655dd704eafd82c734e86cddc84c564b4285",
    "primevul_test_paired.jsonl": "384758c25142b640f1768bb0d334c43f315c580022ae94973c66e77128fb3821",
}
AK = "ASSERT-KTH/PrimeVul/resolve/27ad85f5b7213e219891b6f0c6f03639f24e8c8b/data/"
AK_FILES = {f"{s}_{t}.parquet": f"{s}_{t}-00000-of-00001.parquet"
            for s in ("train", "valid", "test") for t in ("paired", "unpaired")}
JU = "LorenzH/juliet_test_suite_c_1_3/resolve/ad16b1c02813663d7df5211d176edd8133a454c2/"
JU_FILES = {"jts_c_1_3_train.csv": "jts_c_1_3_train.csv", "jts_c_1_3_test.csv": "jts_c_1_3_test.csv"}
QWEN_TOK = "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer.json"

OUT = {}


def say(key, value, label=None):
    OUT[key] = value
    print(f"  {label or key}: {value}")


class Incomplete(Exception):
    pass


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest, tries=6, sha256=None):
    """Download url to dest. Retries with backoff on 5xx/429 (a 502 stopped the first Kaggle
    run) and on incomplete files: short of Content-Length, or not matching `sha256` (a
    silently truncated jsonl stopped a later one). An existing dest is kept only if it
    passes the sha256 check."""
    if os.path.exists(dest):
        if sha256 is None or file_sha256(dest) == sha256:
            return
        print(f"    {dest}: sha256 mismatch, downloading again", flush=True)
        os.remove(dest)
    tmp = dest + ".part"
    for k in range(tries):
        req = urllib.request.Request(url)
        if os.environ.get("HF_TOKEN"):
            req.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
        try:
            n = 0
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                want = r.headers.get("Content-Length")
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    n += len(chunk)
            if want is not None and n != int(want):
                raise Incomplete(f"got {n} of {want} bytes")
            if sha256 is not None and (got := file_sha256(tmp)) != sha256:
                raise Incomplete(f"sha256 {got[:12]}… != pinned {sha256[:12]}…")
            os.replace(tmp, dest)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError, Incomplete,
                http.client.IncompleteRead) as e:
            if k == tries - 1 or (isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code != 429):
                if os.path.exists(tmp):
                    os.remove(tmp)
                raise
            wait = 5 * 2 ** k
            print(f"    {e}; retry {k + 1}/{tries - 1} in {wait}s", flush=True)
            time.sleep(wait)


def download(d, parts=("primevul", "assert_kth", "juliet", "tokenizer"), jsonl_only=False):
    """Fetch the pinned raw files. prepare_data.py needs only the PrimeVul jsonl files
    (parts=("primevul",), jsonl_only=True)."""
    for sub, base, files in (("primevul", PV, PV_FILES), ("assert_kth", AK, AK_FILES),
                             ("juliet", JU, JU_FILES)):
        if sub not in parts:
            continue
        os.makedirs(os.path.join(d, sub), exist_ok=True)
        for local, remote in files.items():
            if jsonl_only and not local.endswith(".jsonl"):
                continue
            print(f"  fetching {sub}/{local}", flush=True)
            fetch(HF + base + remote, os.path.join(d, sub, local),
                  sha256=PV_SHA256.get(local) if sub == "primevul" else None)
    if "tokenizer" in parts:
        fetch(QWEN_TOK, os.path.join(d, "qwen3_tokenizer.json"))


def strip_c(t):
    t = re.sub(r"/\*.*?\*/", "", t, flags=re.S)
    return re.sub(r"//[^\n]*", "", t)


def norm(t):
    return re.sub(r"\s+", "", strip_c(t))


def auc(scores, labels):
    """Mann-Whitney AUC with average ranks for ties."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    n1 = sum(labels)
    n0 = len(labels) - n1
    r1 = sum(r for r, y in zip(ranks, labels) if y)
    return (r1 - n1 * (n1 + 1) / 2) / (n1 * n0)


def pctl(xs, ps):
    xs = sorted(xs)
    return {p: xs[min(len(xs) - 1, int(len(xs) * p / 100))] for p in ps}


def func_name(f):
    m = re.search(r"([A-Za-z_][A-Za-z0-9_:~]*)\s*\(", f.split("{")[0])
    return m.group(1).split("::")[-1] if m else None


# --------------------------------------------------------------------- PrimeVul
def audit_primevul(d, tok_path):
    print("\n## PrimeVul v0.1")
    S = {}
    for s in ("train", "valid", "test", "train_paired", "valid_paired", "test_paired"):
        with open(os.path.join(d, "primevul", f"primevul_{s}.jsonl"), encoding="utf-8") as f:
            S[s] = [json.loads(l) for l in f if l.strip()]
        v = sum(r["target"] for r in S[s])
        say(f"pv_{s}_rows", len(S[s]), f"{s} rows")
        say(f"pv_{s}_vuln", v, f"{s} vulnerable ({v / len(S[s]):.2%})")

    print(" memsafe class of vulnerable functions")
    for s in ("train", "valid", "test", "test_paired"):
        c = collections.Counter(classify(r["cwe"]) for r in S[s] if r["target"] == 1)
        say(f"pv_{s}_classes", dict(c.most_common()), s)
    allv = [r for s in ("train", "valid", "test") for r in S[s] if r["target"] == 1]
    say("pv_other_top_cwes", collections.Counter(
        r["cwe"][0] for r in allv if classify(r["cwe"]) == "other").most_common(10),
        "top CWEs of non-memsafe vulns")

    print(" duplicates, conflicts, leakage (comments + whitespace stripped)")
    H = {}
    for s in ("train", "valid", "test"):
        H[s] = collections.defaultdict(set)
        for r in S[s]:
            H[s][norm(r["func"])].add(r["target"])
        say(f"pv_{s}_dups", len(S[s]) - len(H[s]), f"{s} duplicate rows")
        say(f"pv_{s}_label_conflicts", sum(len(v) > 1 for v in H[s].values()),
            f"{s} texts labeled both ways")
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        o = set(H[a]) & set(H[b])
        say(f"pv_leak_{a}_{b}", [len(o), sum(1 in H[b][k] for k in o)],
            f"{a}->{b} shared texts [total, vulnerable in {b}]")

    print(" split design")
    yr = lambda r: int(m.group(1)) if (m := re.match(r"CVE-(\d{4})", r.get("cve") or "")) else None  # noqa: E731
    for s in ("train", "valid", "test"):
        ys = [y for r in S[s] if r["target"] == 1 and (y := yr(r))]
        say(f"pv_{s}_cve_year", pctl(ys, (0, 50, 100)), f"{s} CVE year min/median/max")
    trp = {r["project"] for r in S["train"]}
    tep = {r["project"] for r in S["test"]}
    say("pv_test_projects_seen", [len(tep & trp), len(tep)], "test projects also in train [seen, total]")
    un = [r for r in S["test"] if r["project"] not in trp]
    say("pv_unseen_project_test", [len(un), sum(r["target"] for r in un),
                                   sum(1 for r in S["test_paired"] if r["project"] not in trp) // 2],
        "unseen-project test [rows, vulnerable, pairs]")

    print(" pairs")
    for s in ("train_paired", "valid_paired", "test_paired"):
        R = S[s]
        ok = sum(1 for i in range(0, len(R) - 1, 2)
                 if {R[i]["target"], R[i + 1]["target"]} == {0, 1}
                 and R[i]["commit_id"] == R[i + 1]["commit_id"])
        say(f"pv_{s}_intact", [ok, len(R) // 2], f"{s} intact pairs [ok, total]")

    print(" LENGTH SHORTCUT")
    T = S["test"]
    say("pv_test_auc_length", round(auc([len(r["func"]) for r in T], [r["target"] for r in T]), 3),
        "test AUC of raw character length as the vulnerability score")
    P = S["test_paired"]
    longer = ties = 0
    for i in range(0, len(P) - 1, 2):
        v, p = (P[i], P[i + 1]) if P[i]["target"] == 1 else (P[i + 1], P[i])
        longer += len(v["func"]) > len(p["func"])
        ties += len(v["func"]) == len(p["func"])
    say("pv_pair_vuln_longer", [longer, ties, len(P) // 2],
        "test pairs where the vulnerable side is longer [longer, ties, pairs]")

    print(" label plausibility vs CVE descriptions")
    named = match = 0
    for r in allv:
        ns = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]{3,})(?:\s+function|\(\))", r.get("cve_desc") or ""))
        if ns:
            named += 1
            match += func_name(r["func"]) in ns
    say("pv_named_fn_match", [match, named], "labeled fn is the fn the CVE names [match, rows naming one]")

    if tok_path and os.path.exists(tok_path):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tok_path)
        random.seed(0)
        for name, R in (("all", random.sample(S["train"], 4000)),
                        ("vulnerable", [r for r in S["train"] if r["target"] == 1])):
            L = [len(tok.encode(r["func"]).ids) for r in R]
            say(f"pv_tokens_{name}", {"pctl": pctl(L, (50, 75, 90, 95, 99)),
                                      **{f"<={k}": round(sum(x <= k for x in L) / len(L), 3)
                                         for k in (512, 1024, 2048)}},
                f"Qwen3 tokens, {name}")

    with open(os.path.join(d, "primevul", "file_info.json")) as f:
        fi = json.load(f)
    for s in ("train", "test", "test_paired"):
        say(f"pv_{s}_file_info", [sum(str(r["func_hash"]) in fi for r in S[s]), len(S[s])],
            f"{s} rows with whole-file context [have, total]")
    return S


# ------------------------------------------------------------------- ASSERT-KTH
def audit_assert(d, S):
    import pandas as pd
    print("\n## ASSERT-KTH/PrimeVul mirror (cross-check)")
    for s in ("train", "valid", "test"):
        A = pd.read_parquet(os.path.join(d, "assert_kth", f"{s}_unpaired.parquet"))
        say(f"ak_{s}_vuln_share", round(float(A.is_vulnerable.mean()), 3), f"{s} share labeled vulnerable")
        by = {str(h): (f, v) for h, f, v in zip(A["hash"], A["func"], A["is_vulnerable"])}
        hit = [(r, by[str(r["func_hash"])]) for r in S[s] if str(r["func_hash"]) in by]
        say(f"ak_{s}_overlap", [len(hit), sum(r["func"] == f for r, (f, _) in hit),
                                sum(bool(r["target"]) == bool(v) for r, (_, v) in hit)],
            f"{s} shared with v0.1 [by hash, identical text, SAME label]")
    A = pd.read_parquet(os.path.join(d, "assert_kth", "train_paired.parquet"))
    by = dict(zip(A["hash"].astype(str), A["is_vulnerable"]))
    hit = [(r["target"], by[str(r["func_hash"])]) for r in S["train_paired"] if str(r["func_hash"]) in by]
    say("ak_train_paired_agree", [sum(bool(a) == bool(b) for a, b in hit), len(hit)],
        "train_paired labels agreeing with v0.1 [agree, shared]")


# ----------------------------------------------------------------------- Juliet
def scrub_juliet(t):
    """Remove every non-semantic giveaway: comments (incl. FLAW/FIX and the
    header naming the CWE), OMITGOOD/OMITBAD guards, and identifiers that
    carry the CWE number or bad/good/G2B/B2G."""
    t = strip_c(t)
    t = re.sub(r"#\s*(?:ifn?def|endif|else|if)\b[^\n]*", "", t)
    t = re.sub(r"\bCWE\d+\w*", "FN", t)
    t = re.sub(r"\w*(?:bad|good|G2B|B2G)\w*", "FN", t, flags=re.I)
    return re.sub(r"\s+", " ", t).strip()


def audit_juliet(d):
    import pandas as pd
    print("\n## Juliet 1.3 (LorenzH mirror)")
    df = pd.concat([pd.read_csv(os.path.join(d, "juliet", f)).assign(split=s)
                    for s, f in (("train", "jts_c_1_3_train.csv"), ("test", "jts_c_1_3_test.csv"))],
                   ignore_index=True).fillna("")
    df["cwe"] = df["filename"].str.extract(r"CWE(\d+)_")[0].astype(int)
    df["multi"] = df["filename"].str.contains(r"_\d+[a-e]\.(?:c|cpp)$")
    say("ju_rows", len(df), "test-case files (each has a bad and a good version)")
    say("ju_class_is_cwe", bool((df["class"] == df["cwe"]).all()), "'class' column equals the CWE")
    say("ju_distinct_cwes", int(df.cwe.nunique()), "distinct CWEs")
    say("ju_multi_file_share", round(float(df.multi.mean()), 3), "parts of multi-file test cases")
    flaw = df["bad"].str.contains("FLAW")
    say("ju_bad_has_flaw", round(float(flaw.mean()), 3), "bad version carries a FLAW marker")
    say("ju_good_has_potential_flaw", round(float(df["good"].str.contains("POTENTIAL FLAW").mean()), 3),
        "good version carries 'POTENTIAL FLAW' (good source + bad sink, by design)")
    for name, pat in (("cwe_in_text", r"CWE[- ]?\d+"), ("bad_ident", r"\w*bad\w*")):
        say(f"ju_shortcut_{name}", [round(float(df[c].str.contains(pat, case=False).mean()), 3)
                                    for c in ("bad", "good")], f"shortcut {name} [in bad, in good]")
    df["b"] = df["bad"].map(scrub_juliet)
    df["g"] = df["good"].map(scrub_juliet)
    same = df["b"] == df["g"]
    say("ju_identical_after_scrub", [int(same.sum()), round(float(same.mean()), 3),
                                     round(float(same[df.multi].mean()), 3),
                                     round(float(same[~df.multi].mean()), 3)],
        "bad == good after scrubbing [rows, share, share multi-file, share single-file]")
    say("ju_unique_scrubbed_bad", int(df["b"].nunique()), "unique scrubbed bad texts")
    tr = set(df.loc[df.split == "train", "b"]) | set(df.loc[df.split == "train", "g"])
    say("ju_mirror_split_leak", round(float(df.loc[df.split == "test", "b"].isin(tr).mean()), 3),
        "mirror test bad texts found verbatim in mirror train")
    df["cls"] = df["cwe"].map(lambda c: classify([c]))
    usable = df[~same]

    # Found in Phase 2: the mirror's GOOD text often has no function at all.
    from tree_sitter import Language, Parser
    import tree_sitter_c
    import tree_sitter_cpp
    parsers = {"c": Parser(Language(tree_sitter_c.language())),
               "cpp": Parser(Language(tree_sitter_cpp.language()))}

    def n_funcs(src, lang):
        stack, n = [parsers[lang].parse(src.encode("utf-8", "replace")).root_node], 0
        while stack:
            node = stack.pop()
            if node.type == "function_definition":
                n += 1
                continue
            stack.extend(node.children)
        return n

    mem = df[df["cls"].isin(CLASSES[1:])
             & ~df["filename"].str.contains(r"_\d+[a-e]\.(?:c|cpp)$|_(?:bad|good\w*)\.cpp$")]
    lang = mem["filename"].str.endswith(".cpp").map({True: "cpp", False: "c"})
    no_good = [n_funcs(g, l) == 0 for g, l in zip(mem["good"], lang)]
    say("ju_single_file_mem_good_without_functions", [int(sum(no_good)), len(no_good),
                                                      round(sum(no_good) / len(no_good), 3)],
        "single-file memory test cases whose GOOD text has no function [n, of, share]")
    say("ju_classes", {c: [int((df.cls == c).sum()), int((usable.cls == c).sum())]
                       for c in CLASSES[1:]}, "memsafe rows [all, usable]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="cache dir for downloads")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--report", default=os.path.join(os.path.dirname(__file__), "..", "reports",
                                                     "code_data_audit.json"))
    a = ap.parse_args()
    if a.download:
        download(a.data)
    S = audit_primevul(a.data, os.path.join(a.data, "qwen3_tokenizer.json"))
    audit_assert(a.data, S)
    audit_juliet(a.data)
    with open(a.report, "w") as f:
        json.dump(OUT, f, indent=1, default=str)
    print(f"\nwrote {os.path.normpath(a.report)}")


if __name__ == "__main__":
    main()
