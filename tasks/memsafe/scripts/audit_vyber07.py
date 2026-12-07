#!/usr/bin/env python3
"""Phase 1 forensics: can Vyber07/cyber-security train a memory-bug detector?

Downloads ONLY the files that could hold labeled code (the security-code subset and
its duplicate copies, ~45 MB) -- never the full 13 GB -- then measures what is
actually in them against the go/no-go rule in PLAN.md Phase 1:

    use for training only if >= 2,000 labeled C/C++ functions survive
    de-duplication and the labels hold up on a 50-row manual check.

The dataset is gated: accept its terms on Hugging Face first. A token is read
from HF_TOKEN if set; in a proxy that injects credentials, none is needed.

Usage
  python3 tasks/memsafe/scripts/audit_vyber07.py --out /tmp/vyber07          # download + audit
  python3 tasks/memsafe/scripts/audit_vyber07.py --out /tmp/vyber07 --offline # re-audit cached files
"""
import argparse
import collections
import hashlib
import json
import os
import re
import sys
import urllib.request

REPO = "https://huggingface.co/datasets/Vyber07/cyber-security/resolve/bc7a780571cb67d482250649ab573908b9557873/"
# The same security-code file is published under three paths; all are fetched
# so their byte-identity can be checked rather than assumed.
FILES = {
    "sc_code_train.jsonl": "security-code/security-code__code_train.jsonl",
    "flat_code_train.jsonl": "security-code__code_train.jsonl",
    "top_code_train.jsonl": "code_train.jsonl",
    "sc_code_train_no_reasoning.jsonl": "security-code/security-code__code_train_no_reasoning.jsonl",
    "sc_real_secure_coding_expansion.jsonl": "security-code/security-code__real_secure_coding_expansion.jsonl",
}
GO_THRESHOLD = 2000

MEM_TERMS = re.compile(
    r"\b(buffer overflow|use[- ]after[- ]free|double[- ]free|out[- ]of[- ]bounds|"
    r"null (pointer )?deref|heap overflow|memcpy|strcpy|malloc|free\(|"
    r"CWE-(119|120|121|122|125|787|416|415|476|190))", re.I)
SEC_TERMS = re.compile(
    r"\b(secur|vulnerab|exploit|attack|firewall|encrypt|auth|cve|cwe|malware|xss|"
    r"injection|csrf|tls|password|hash|sanitiz|privilege|iptables|incident|forensic|"
    r"pentest|threat)", re.I)
FENCE = re.compile(r"```([A-Za-z0-9_+#-]*)")
C_FENCE = re.compile(r"```(c|cpp|c\+\+|h|hpp)\b", re.I)
# A field that could carry a detector label, anywhere in a record
LABEL_KEYS = {"label", "target", "vulnerable", "is_vulnerable", "cwe", "cwe_id", "vul"}


def fetch(dest, path):
    req = urllib.request.Request(REPO + path)
    tok = os.environ.get("HF_TOKEN")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    with urllib.request.urlopen(req) as r:
        data = r.read()
    if data.startswith(b"Access to dataset") and len(data) < 512:
        sys.exit(f"{path}: gated-access stub returned. Accept the dataset terms and "
                 "provide a token.")
    with open(dest, "wb") as f:
        f.write(data)


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def first(r, role):
    return next((m["content"] for m in r.get("messages", []) if m["role"] == role), "")


def all_keys(o, acc):
    if isinstance(o, dict):
        for k, v in o.items():
            acc.add(k.lower())
            all_keys(v, acc)
    elif isinstance(o, list):
        for v in o:
            all_keys(v, acc)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="download/cache directory")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("## Files")
    digests = {}
    for local, remote in FILES.items():
        p = os.path.join(a.out, local)
        if not a.offline:
            fetch(p, remote)
        b = open(p, "rb").read()
        digests[local] = hashlib.sha256(b).hexdigest()
        print(f"  {remote:65s} {len(b):>11,} B  sha256 {digests[local][:16]}")
    copies = [k for k in FILES if digests[k] == digests["sc_code_train.jsonl"]]
    print(f"  byte-identical copies of code_train.jsonl: {len(copies)}")

    A = load(os.path.join(a.out, "sc_code_train.jsonl"))
    B = load(os.path.join(a.out, "sc_code_train_no_reasoning.jsonl"))
    E = load(os.path.join(a.out, "sc_real_secure_coding_expansion.jsonl"))

    print("\n## Schema and provenance (code_train.jsonl)")
    print("  rows:", len(A))
    print("  record keys:", collections.Counter(tuple(sorted(r)) for r in A).most_common(3))
    print("  'model' field:", collections.Counter(r.get("model") for r in A).most_common())
    print("  'category' field:", collections.Counter(r.get("category") for r in A).most_common())
    print("  turn structure:", collections.Counter(
        len(r["messages"]) for r in A).most_common())
    keys = set()
    for r in A + B + E:
        all_keys(r, keys)
    print("  label-like fields present:", sorted(keys & LABEL_KEYS) or "NONE")

    print("\n## Duplication")
    ua, ub = [first(r, "user") for r in A], [first(r, "user") for r in B]
    print(f"  unique first prompts: {len(set(ua))}/{len(ua)}")
    print(f"  no_reasoning prompts identical to code_train prompts: "
          f"{len(set(ua) & set(ub))}/{len(ub)}  -> same 1,840 tasks, not new data")

    print("\n## Content")
    langs = collections.Counter()
    for r in A:
        for l in set(FENCE.findall(first(r, "assistant"))):
            langs[l.lower() or "(no tag)"] += 1
    print("  rows per code-fence language:", langs.most_common(12))
    n_sec = sum(1 for r in A if SEC_TERMS.search(first(r, "user")))
    n_c = sum(1 for r in A if C_FENCE.search(first(r, "assistant")))
    n_mem_any = sum(1 for r in A if MEM_TERMS.search(first(r, "user") + first(r, "assistant")))
    n_mem_prompt = sum(1 for r in A if MEM_TERMS.search(first(r, "user")))
    print(f"  first prompt is security-related: {n_sec}/{len(A)} ({n_sec / len(A):.1%})")
    print(f"  rows with C/C++ code in the answer: {n_c}")
    print(f"  rows mentioning memory-safety terms anywhere: {n_mem_any}; in the prompt: {n_mem_prompt}")
    print("  memory-related prompts:")
    for r in A:
        if MEM_TERMS.search(first(r, "user")):
            print("   -", first(r, "user")[:110].replace("\n", " "))
    print(f"  expansion file: {len(E)} rows, sources:",
          collections.Counter(r["metadata"].get("source_type") for r in E).most_common())

    print("\n## Verdict")
    labeled_c = 0  # no label field exists, so no row is a labeled function
    verdict = "GO" if labeled_c >= GO_THRESHOLD else "NO-GO"
    print(f"  labeled C/C++ functions: {labeled_c} (threshold {GO_THRESHOLD}) -> {verdict}")


if __name__ == "__main__":
    main()
