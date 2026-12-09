#!/usr/bin/env python3
"""A second, independent buggy-vs-fixed benchmark from SecVulEval, deduplicated against PrimeVul.

Why: PrimeVul test holds 240 pairs, and only 24 of them have the buggy side LONGER than the
fix. Those 24 carry half the weight of the length-balanced pair accuracy (bar 1), so it is too
noisy to settle comparisons (reports/mixed.md). This builds more pairs from another source.

Source: arag0rn/SecVulEval on Hugging Face (MIT; C/C++ functions from NVD CVEs, with real
commit ids, cve_list, cwe_list, and fixed_func_idx linking a vulnerable function to its fix).
Pinned: dataset revision REVISION, parquet sha256 PARQUET_SHA256 (checked before reading).

Rules, fixed before any model scores the benchmark:
  1. a vulnerable function whose fixed version is in the set (fixed_func_idx), and whose CWEs
     map to exactly one memsafe class (classes.classify, the rule prepare_data.py applies);
  2. drop the pair if the two sides are identical after prepare_data.norm (comments and
     whitespace removed);
  3. drop the pair if ANY of its CVEs, its commit, or either side's normalised text appears
     anywhere in raw PrimeVul (train, valid and test, paired and unpaired files);
  4. inside the benchmark, a pair is dropped if either side's normalised text already appeared
     in an earlier pair (by SecVulEval idx), so no text is scored twice.
The benchmark is TEST-ONLY: never used to pick a model, an epoch, a threshold or a weight.

Rows use PrimeVul's processed schema (id, func, target, label, pair_id, project, n_chars, cve,
commit_id, cwe, source, split), so metrics.py, compare_models.py --data and
length_balanced_pairs.py --data work unchanged. unseen_project: the project (case-insensitive)
is not in PrimeVul's processed train split.

Outputs:
  * <out>/secvul/pairs.jsonl            (gitignored, like every dataset)
  * reports/secvul_bench.json           (committed: provenance, sha256, counts per rule)

  python3 -I tasks/memsafe/scripts/build_pair_bench.py --parquet <dl>/train.parquet \
      --primevul-raw <raw>/primevul
"""
import argparse
import collections
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from classes import CLASSES, classify  # noqa: E402
from prepare_data import norm  # noqa: E402

TASK = os.path.dirname(HERE)
REVISION = "bde3e7c3225cc61c9ad727133737255428a2ea3d"
PARQUET_SHA256 = "56593aaee0b84611cc85d59ffd716a63f0639960c4815e9e678ed15ad06180c2"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def as_list(x):
    if x is None:
        return []
    if isinstance(x, str):
        return re.findall(r"[A-Za-z0-9-]+", x) if x.startswith("[") else [x]
    return [str(v) for v in x]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--primevul-raw", required=True, help="folder with primevul_{train,valid,test}[_paired].jsonl")
    ap.add_argument("--out", default=os.path.join(TASK, "data", "processed"))
    ap.add_argument("--manifest", default=os.path.join(TASK, "reports", "secvul_bench.json"))
    a = ap.parse_args()
    import pandas as pd

    got = sha256(a.parquet)
    if got != PARQUET_SHA256:
        sys.exit(f"parquet sha256 {got} != pinned {PARQUET_SHA256}")

    # ---- PrimeVul: every CVE, commit and normalised text, from the raw files
    pv_cve, pv_commit, pv_norm = set(), set(), set()
    for s in ("train", "valid", "test"):
        for suf in ("", "_paired"):
            with open(os.path.join(a.primevul_raw, f"primevul_{s}{suf}.jsonl"), encoding="utf-8") as f:
                for l in f:
                    r = json.loads(l)
                    pv_cve.update(c.upper() for c in as_list(r.get("cve")) if c.upper().startswith("CVE-"))
                    pv_commit.add(str(r["commit_id"]).lower())
                    pv_norm.add(norm(r["func"]))
    with open(os.path.join(a.out, "primevul", "train.jsonl"), encoding="utf-8") as f:
        train_projects = {json.loads(l)["project"].lower() for l in f}
    print(f"PrimeVul raw: {len(pv_cve):,} CVEs, {len(pv_commit):,} commits, {len(pv_norm):,} texts")

    df = pd.read_parquet(a.parquet, columns=["idx", "project", "commit_id", "is_vulnerable", "func_body",
                                              "cve_list", "cwe_list", "fixed_func_idx", "filepath"])
    by_idx = {int(r.idx): r for r in df.itertuples(index=False)}
    vul = sorted((r for r in by_idx.values() if r.is_vulnerable), key=lambda r: int(r.idx))
    st = collections.Counter(vulnerable_rows=len(vul))
    rows, seen, kept = [], set(), collections.Counter()
    for v in vul:
        if v.fixed_func_idx is None or v.fixed_func_idx != v.fixed_func_idx:  # NaN
            st["no_fixed_version"] += 1
            continue
        fx = by_idx.get(int(v.fixed_func_idx))
        if fx is None or fx.is_vulnerable:
            st["fixed_version_missing_or_vulnerable"] += 1
            continue
        cwes = as_list(v.cwe_list)
        label = classify(cwes)
        if label not in CLASSES:
            st[f"cwe_{label}"] += 1  # other (non-memory) or multi (several memsafe classes)
            continue
        nv, nf = norm(v.func_body), norm(fx.func_body)
        if nv == nf:
            st["sides_identical_after_norm"] += 1
            continue
        cves = [c.upper() for c in as_list(v.cve_list)]
        if any(c in pv_cve for c in cves):
            st["in_primevul_by_cve"] += 1
            continue
        if str(v.commit_id).lower() in pv_commit:
            st["in_primevul_by_commit"] += 1
            continue
        if nv in pv_norm or nf in pv_norm:
            st["in_primevul_by_text"] += 1
            continue
        if nv in seen or nf in seen:
            st["duplicate_text_within_benchmark"] += 1
            continue
        seen |= {nv, nf}
        pid = f"sv-{int(v.idx)}"
        lang = "cpp" if re.search(r"\.(cc|cpp|cxx|hpp|hh)$", str(v.filepath)) else "c"
        for r, tgt in ((v, 1), (fx, 0)):
            rows.append({"id": f"sv-{int(r.idx)}-{tgt}", "source": "secvuleval", "split": "secvul",
                         "func": r.func_body, "label": label if tgt else "safe", "target": tgt,
                         "cwe": cwes, "cve": cves[0] if cves else None, "project": r.project,
                         "commit_id": r.commit_id, "lang": lang, "n_chars": len(r.func_body),
                         "pair_id": pid, "unseen_project": r.project.lower() not in train_projects,
                         "cve_year": int(cves[0][4:8]) if cves and cves[0][4:8].isdigit() else None})
        kept[label] += 1
    n_pairs = len(rows) // 2
    st["pairs_kept"] = n_pairs

    # rule 3 is asserted, not trusted
    assert not any(r["cve"] in pv_cve for r in rows if r["cve"])
    assert not any(r["commit_id"].lower() in pv_commit for r in rows)
    assert not any(norm(r["func"]) in pv_norm for r in rows)

    od = os.path.join(a.out, "secvul")
    os.makedirs(od, exist_ok=True)
    path = os.path.join(od, "pairs.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    pairs = [(rows[i], rows[i + 1]) for i in range(0, len(rows), 2)]
    shorter = sum(v["n_chars"] < x["n_chars"] for v, x in pairs)
    longer = sum(v["n_chars"] > x["n_chars"] for v, x in pairs)
    man = {
        "source": {"dataset": "arag0rn/SecVulEval", "revision": REVISION, "license": "MIT",
                   "file": "data/train-00000-of-00001.parquet", "sha256": PARQUET_SHA256},
        "rules": __doc__.split("Rules, fixed before any model scores the benchmark:")[1].split("Rows use")[0].strip(),
        "pairs_jsonl_sha256": sha256(path),
        "counts": dict(st),
        "pairs": n_pairs,
        "buggy_shorter": shorter, "buggy_longer": longer, "same_length": n_pairs - shorter - longer,
        "classes": dict(kept.most_common()),
        "unseen_project_pairs": sum(v["unseen_project"] for v, _ in pairs),
        "projects": len({v["project"] for v, _ in pairs}),
        "cve_years": dict(sorted(collections.Counter(v["cve_year"] for v, _ in pairs).items(),
                                 key=lambda t: (t[0] is None, t[0] or 0))),
        "median_chars": {"vulnerable": sorted(v["n_chars"] for v, _ in pairs)[n_pairs // 2] if n_pairs else None,
                         "fixed": sorted(x["n_chars"] for _, x in pairs)[n_pairs // 2] if n_pairs else None},
    }
    with open(a.manifest, "w") as f:
        json.dump(man, f, indent=1, default=str)
    print(json.dumps({k: man[k] for k in man if k not in ("rules", "source")}, indent=1, default=str))
    print("wrote", path, "and", a.manifest)


if __name__ == "__main__":
    main()
