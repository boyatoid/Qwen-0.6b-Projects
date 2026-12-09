#!/usr/bin/env python3
"""Extra TRAINING data from MegaVul: memory-bug vulnerable/fixed pairs plus unchanged functions.

Why: no training-signal change moved buggy-vs-fixed accuracy (reports/signal.md, mixed.md,
secvul_bench.md); the one lever left is the amount of real buggy/fixed examples. PrimeVul
train holds 1,881 memory pairs.

Source: MegaVul C/C++ (Ni et al., MSR 2024; github.com/Icyrockton/MegaVul), file
megavul/c_cpp/megavul_simple.json from the Kaggle re-upload of the authors' release
(marcdamie/megavul-a-cc-java-vulnerability-dataset, GPL-3.0). Pinned by sha256 (JSON_SHA256).
GPL-3.0: the data is used to train locally; whether weights trained on it may be shipped is a
licence question to settle before release.

A vulnerable MegaVul row (is_vul) holds the function before the fix (func_before) and after it
(func). A non-vulnerable row is a function from the same fix commit's files that the fix did
not touch; PrimeVul builds its safe functions the same way.

Rules, fixed before any model trains on the data:
  1. pairs: a vulnerable row whose CWEs map to exactly one memsafe class (classes.classify,
     the rule prepare_data.py applies), and whose two sides differ after prepare_data.norm;
  2. time: drop every row whose CVE year is after MAX_CVE_YEAR (2022), so the SecVulEval
     benchmark's 2023-2024 pairs are strictly later than all added training data;
  3. evaluation stays clean: drop a row (pair or safe function) if
       - its CVE or its commit appears in raw PrimeVul valid or test (paired and unpaired files)
         or in the SecVulEval benchmark,
       - its normalised text (either side of a pair) appears in raw PrimeVul valid or test or
         in the benchmark,
       - its project + function name matches a vulnerable function of raw PrimeVul valid or
         test or any benchmark function (no other version of an evaluated function);
  4. no duplicates of PrimeVul train: drop a row if its normalised text (either side) appears
     in raw PrimeVul train (paired and unpaired). Safe functions are kept whatever their
     commit's CWE, as PrimeVul's are;
  5. inside the set, a text appears once (pairs first, in file order; then safe functions);
     a safe function whose text equals either side of a kept pair is dropped.
Rule 3 is asserted after the build.

Rows use PrimeVul's processed schema (id, func, target, label, pair_id, project, n_chars, cve,
commit_id, cwe, source, split, lang), so train_qwen.py can merge them with PrimeVul train.

Outputs:
  * <out>/megavul/train.jsonl   (gitignored, like every dataset)
  * reports/megavul_train.json  (committed: provenance, sha256, counts per rule)

  python3 -I tasks/memsafe/scripts/build_megavul_train.py --json <dl>/megavul_simple.json \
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
from repeat_offenders import func_name  # noqa: E402

TASK = os.path.dirname(HERE)
JSON_SHA256 = "5316dc02e04f4dfd6a9c93e146236ed76da17d8473e1f4721f7e49dc23424b84"
MAX_CVE_YEAR = 2022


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
        return re.findall(r"CWE-[A-Za-z0-9]+|CVE-\d+-\d+", x) if x.startswith("[") else [x]
    return [str(v) for v in x]


def truthy(x):
    return x is True or str(x).lower() == "true"


def cve_year(c):
    m = re.match(r"CVE-(\d{4})-", str(c or "").upper())
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", required=True, help="megavul_simple.json (C/C++)")
    ap.add_argument("--primevul-raw", required=True, help="folder with primevul_{train,valid,test}[_paired].jsonl")
    ap.add_argument("--out", default=os.path.join(TASK, "data", "processed"))
    ap.add_argument("--bench", default=None, help="default <out>/secvul/pairs.jsonl")
    ap.add_argument("--manifest", default=os.path.join(TASK, "reports", "megavul_train.json"))
    a = ap.parse_args()

    got = sha256(a.json)
    if got != JSON_SHA256:
        sys.exit(f"json sha256 {got} != pinned {JSON_SHA256}")

    # ---- what must stay unseen: PrimeVul valid/test and the benchmark
    ev_cve, ev_commit, ev_norm, ev_name = set(), set(), set(), set()
    tr_norm = set()
    for s in ("train", "valid", "test"):
        for suf in ("", "_paired"):
            with open(os.path.join(a.primevul_raw, f"primevul_{s}{suf}.jsonl"), encoding="utf-8") as f:
                for l in f:
                    r = json.loads(l)
                    if s == "train":
                        tr_norm.add(norm(r["func"]))
                        continue
                    ev_cve.update(c.upper() for c in as_list(r.get("cve")) if c.upper().startswith("CVE-"))
                    ev_commit.add(str(r["commit_id"]).lower())
                    ev_norm.add(norm(r["func"]))
                    if int(r["target"]) == 1:
                        ev_name.add((str(r["project"]).lower(), func_name(r["func"])))
    n_pv = (len(ev_cve), len(ev_commit), len(ev_norm), len(ev_name))
    with open(a.bench or os.path.join(a.out, "secvul", "pairs.jsonl"), encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            if r.get("cve"):
                ev_cve.add(r["cve"].upper())
            ev_commit.add(str(r["commit_id"]).lower())
            ev_norm.add(norm(r["func"]))
            ev_name.add((str(r["project"]).lower(), func_name(r["func"])))
    print(f"protected: PrimeVul valid/test {n_pv[0]:,} CVEs, {n_pv[1]:,} commits, {n_pv[2]:,} texts, "
          f"{n_pv[3]:,} vulnerable names; with the benchmark {len(ev_cve):,} / {len(ev_commit):,} / "
          f"{len(ev_norm):,} / {len(ev_name):,}. PrimeVul train texts {len(tr_norm):,}")

    with open(a.json, encoding="utf-8") as f:
        data = json.load(f)
    print(f"MegaVul C/C++: {len(data):,} rows")

    def protected(r, texts):
        if str(r["cve_id"]).upper() in ev_cve:
            return "eval_cve"
        if str(r["commit_hash"]).lower() in ev_commit:
            return "eval_commit"
        if any(t in ev_norm for t in texts):
            return "eval_text"
        if (str(r["repo_name"]).lower(), func_name(r["func_before"] or r["func"])) in ev_name:
            return "eval_project_and_name"
        if any(t in tr_norm for t in texts):
            return "in_primevul_train_by_text"
        return None

    def lang(path):
        return "cpp" if re.search(r"\.(cc|cpp|cxx|hpp|hh|c\+\+)$", str(path)) else "c"

    st_p, st_s = collections.Counter(), collections.Counter()
    rows, seen, kept = [], set(), collections.Counter()
    # ---- pairs (rule 1), in file order
    for i, r in enumerate(data):
        if not truthy(r.get("is_vul")):
            continue
        st_p["vulnerable_rows"] += 1
        yr = cve_year(r["cve_id"])
        if yr is None or yr > MAX_CVE_YEAR:
            st_p["cve_after_2022_or_missing"] += 1
            continue
        cwes = as_list(r.get("cwe_ids"))
        label = classify(cwes)
        if label not in CLASSES or label == "safe":
            st_p[f"cwe_{label}"] += 1
            continue
        before, after = r.get("func_before") or "", r.get("func") or ""
        nv, nf = norm(before), norm(after)
        if not nv or not nf or nv == nf:
            st_p["sides_missing_or_identical_after_norm"] += 1
            continue
        why = protected(r, (nv, nf))
        if why:
            st_p[why] += 1
            continue
        if nv in seen or nf in seen:
            st_p["duplicate_text_within_set"] += 1
            continue
        seen |= {nv, nf}
        pid = f"mv-{i}"
        for code, tgt in ((before, 1), (after, 0)):
            rows.append({"id": f"{pid}-{tgt}", "source": "megavul", "split": "train", "func": code,
                         "label": label if tgt else "safe", "target": tgt, "cwe": cwes,
                         "cve": str(r["cve_id"]).upper(), "project": r["repo_name"],
                         "commit_id": r["commit_hash"], "lang": lang(r.get("file_path")),
                         "n_chars": len(code), "pair_id": pid})
        kept[label] += 1
    n_pairs = len(rows) // 2
    st_p["pairs_kept"] = n_pairs

    # ---- safe functions: untouched functions of the same fix commits
    for i, r in enumerate(data):
        if truthy(r.get("is_vul")):
            continue
        st_s["safe_rows"] += 1
        yr = cve_year(r["cve_id"])
        if yr is None or yr > MAX_CVE_YEAR:
            st_s["cve_after_2022_or_missing"] += 1
            continue
        code = r.get("func") or r.get("func_before") or ""
        t = norm(code)
        if not t:
            st_s["empty_after_norm"] += 1
            continue
        why = protected(r, (t,))
        if why:
            st_s[why] += 1
            continue
        if t in seen:
            st_s["duplicate_text_within_set"] += 1
            continue
        seen.add(t)
        rows.append({"id": f"mv-{i}-s", "source": "megavul", "split": "train", "func": code,
                     "label": "safe", "target": 0, "cwe": [], "cve": str(r["cve_id"]).upper(),
                     "project": r["repo_name"], "commit_id": r["commit_hash"],
                     "lang": lang(r.get("file_path")), "n_chars": len(code), "pair_id": None})
    st_s["safe_kept"] = len(rows) - 2 * n_pairs

    # rule 3 is asserted, not trusted
    assert not any(r["cve"] in ev_cve for r in rows)
    assert not any(str(r["commit_id"]).lower() in ev_commit for r in rows)
    assert not any(norm(r["func"]) in ev_norm for r in rows)
    assert not any((str(r["project"]).lower(), func_name(r["func"])) in ev_name for r in rows if r["target"] == 1)
    assert not any(cve_year(r["cve"]) > MAX_CVE_YEAR for r in rows)

    od = os.path.join(a.out, "megavul")
    os.makedirs(od, exist_ok=True)
    path = os.path.join(od, "train.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    pairs = [(rows[i], rows[i + 1]) for i in range(0, 2 * n_pairs, 2)]
    shorter = sum(v["n_chars"] < x["n_chars"] for v, x in pairs)
    longer = sum(v["n_chars"] > x["n_chars"] for v, x in pairs)
    man = {
        "source": {"dataset": "MegaVul C/C++ (Ni et al., MSR 2024), Kaggle re-upload "
                              "marcdamie/megavul-a-cc-java-vulnerability-dataset",
                   "license": "GPL-3.0", "file": "megavul/c_cpp/megavul_simple.json", "sha256": JSON_SHA256},
        "rules": __doc__.split("Rules, fixed before any model trains on the data:")[1].split("Rule 3 is asserted")[0].strip(),
        "max_cve_year": MAX_CVE_YEAR,
        "train_jsonl_sha256": sha256(path),
        "rows": len(rows),
        "counts_pairs": dict(st_p), "counts_safe": dict(st_s),
        "pairs": n_pairs, "safe_functions": len(rows) - 2 * n_pairs,
        "buggy_shorter": shorter, "buggy_longer": longer, "same_length": n_pairs - shorter - longer,
        "classes": dict(kept.most_common()),
        "projects": len({v["project"] for v, _ in pairs}),
        "cve_years": dict(sorted(collections.Counter(cve_year(v["cve"]) for v, _ in pairs).items())),
    }
    with open(a.manifest, "w") as f:
        json.dump(man, f, indent=1, default=str)
    print(json.dumps({k: man[k] for k in man if k not in ("rules", "source")}, indent=1, default=str))
    print("wrote", path, "and", a.manifest)


if __name__ == "__main__":
    main()
