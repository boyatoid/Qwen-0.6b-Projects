#!/usr/bin/env python3
"""Ask an API LLM whether each buggy/fixed pair is really a memory-safety fix in that function.

This is label checking, not benchmarking: the model sees the function BEFORE the fix, the diff
to the fixed version, the CVE and CWE ids, and the commit message when the data has one. It
answers per pair:

  verdict     yes      the before-version of THIS function has a memory-safety bug that the
                       change removes
              no       the change refactors, adapts to a change elsewhere, fixes a non-memory
                       bug, or the bug lives in another function
              unclear  can't tell from this function
  detectable  yes/no   could an expert find the bug from the before-version alone, no diff
  bug_type    oob, uaf, double_free, null_deref, int_overflow, or other

Used for (PLAN.md, "Next round"): how many benchmark pairs carry a real in-function label (the
label ceiling), and which training pairs to keep (cleaned labels).

  * The same transport, cache and budget rules as llm_bench.py: a fixed shuffled order (--seed),
    --pairs N keeps the first N, every answer is cached on disk before use (a rerun never pays
    twice), and --budget-usd is a hard stop that reserves each call's worst case first.
  * Pairs whose before-function or diff is longer than --max-chars / --max-diff-chars are not
    sent; they are recorded as verdict "too_long".
  * Output: <out-dir>/<name>.jsonl (one line per pair) and <name>.summary.json.

  python3 tasks/memsafe/scripts/verify_pairs.py --data data/processed/secvul/pairs.jsonl \\
      --name secvul-v1 --pairs 40 --dry-run
"""
import argparse
import concurrent.futures as cf
import difflib
import hashlib
import json
import os
import random
import re
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from llm_bench import post, usage_of  # noqa: E402

TASK = os.path.dirname(HERE)
PROMPT_VERSION = "verify-v1"
TYPES = ["oob", "uaf", "double_free", "null_deref", "int_overflow", "other"]
SYSTEM = "You are an expert C/C++ security auditor. You answer with JSON only."
USER = """A commit changed the C/C++ function below. Dataset metadata says the commit fixes {cve} \
({cwe}).{msg}

The function BEFORE the change:
```c
{before}
```

The change, as a unified diff from before to after:
```diff
{diff}
```

Question 1: does the BEFORE version of this function itself contain a memory-safety bug (an \
out-of-bounds read or write, use after free, double free, NULL pointer dereference, or an \
integer overflow or underflow that leads to a memory error) that this change removes? Answer \
"yes" only if the bug is in this function's own code and this change fixes it here. Answer "no" \
if the change only refactors, renames, reformats, adds logging, adapts to a change made in \
another function, fixes a bug that is not a memory-safety bug, or if the bug lives elsewhere. \
Answer "unclear" if you cannot tell from this function.

Question 2: could an expert reviewer find that bug from the BEFORE function alone, without \
seeing the diff? ("no" if question 1 is not "yes".)

Reply with one JSON object and nothing else:
{{"verdict": "yes|no|unclear", "detectable": "yes|no", "bug_type": "oob|uaf|double_free|null_deref|int_overflow|other"}}"""


def load_pairs(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    by = {}
    for r in rows:
        if r.get("pair_id"):
            by.setdefault(r["pair_id"], {})[int(r["target"])] = r
    return [(pid, d[1], d[0]) for pid, d in by.items() if 0 in d and 1 in d]


def commit_messages(parquet):
    """SecVulEval: pair_id sv-<idx of the vulnerable row> -> commit message."""
    if not parquet or not os.path.exists(parquet):
        return {}
    import pyarrow.parquet as pq
    t = pq.read_table(parquet, columns=["idx", "commit_message"]).to_pylist()
    return {f"sv-{int(r['idx'])}": (r["commit_message"] or "") for r in t}


def commit_messages_jsonl(path):
    """A raw jsonl with commit_id and commit_message (raw PrimeVul): commit_id -> message."""
    out = {}
    if path and os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            r = json.loads(l)
            m = (r.get("commit_message") or "").strip()
            if r.get("commit_id") and m and m != "None":
                out.setdefault(r["commit_id"], m)
    return out


def make_diff(before, after):
    d = difflib.unified_diff(before.splitlines(), after.splitlines(), "before", "after", lineterm="", n=3)
    return "\n".join(list(d)[2:])


def cache_key(model, before, after, extra):
    h = hashlib.sha256()
    for part in (model, PROMPT_VERSION, before, after, extra):
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def parse(content):
    if not content:
        return None
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", content, re.S))):
        try:
            d = json.loads(m.group(0))
        except ValueError:
            continue
        v = str(d.get("verdict", "")).strip().lower()
        if v in ("yes", "no", "unclear"):
            det = str(d.get("detectable", "")).strip().lower()
            t = str(d.get("bug_type", "")).strip().lower()
            return {"verdict": v, "detectable": det if det in ("yes", "no") else None,
                    "bug_type": t if t in TYPES else None}
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="a jsonl with pair_id/target rows")
    ap.add_argument("--name", required=True)
    ap.add_argument("--pairs", type=int, default=None, help="first N pairs of the shuffled order")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--parquet", default=None, help="SecVulEval parquet, for commit messages")
    ap.add_argument("--commit-jsonl", default=None, help="raw jsonl with commit_id + commit_message (PrimeVul)")
    ap.add_argument("--msg-chars", type=int, default=1500)
    ap.add_argument("--max-chars", type=int, default=24000)
    ap.add_argument("--max-diff-chars", type=int, default=12000)
    ap.add_argument("--base-url", default="https://nano-gpt.com/api/v1")
    ap.add_argument("--model", default="z-ai/glm-5.3")
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--price-in", type=float, default=0.6, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=1.1, help="USD per 1M output tokens")
    ap.add_argument("--budget-usd", type=float, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--cache-dir", default=os.path.join(TASK, "data", "teacher_cache", "verify"))
    ap.add_argument("--out-dir", default=os.path.join(TASK, "reports", "runs", "verify"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    pairs = load_pairs(a.data)
    pairs.sort(key=lambda p: p[0])
    random.Random(a.seed).shuffle(pairs)
    if a.pairs:
        pairs = pairs[:a.pairs]
    msgs = commit_messages(a.parquet)
    by_commit = commit_messages_jsonl(a.commit_jsonl)

    jobs = []
    for pid, v, f in pairs:
        before, after = v["func"], f["func"]
        diff = make_diff(before, after)
        msg = (msgs.get(pid) or by_commit.get(v.get("commit_id")) or "").strip()
        msg_s = f"\n\nCommit message (may be cut short):\n{msg[:a.msg_chars]}" if msg else ""
        if len(before) > a.max_chars or len(diff) > a.max_diff_chars:
            jobs.append((pid, v, None, None))
            continue
        prompt = USER.format(cve=v.get("cve") or "an unnamed vulnerability", cwe=v.get("cwe") or "no CWE",
                             msg=msg_s, before=before, diff=diff)
        jobs.append((pid, v, prompt, cache_key(a.model, before, after, msg_s)))
    est_in = sum(len(p) / 3.2 + 60 for _, _, p, _ in jobs if p)
    print(f"{len(jobs)} pairs ({sum(1 for j in jobs if j[2] is None)} too long); "
          f"~{est_in / 1e6:.2f}M input tokens, ~${est_in * a.price_in / 1e6 + len(jobs) * 150 * a.price_out / 1e6:.2f} expected")
    if a.dry_run:
        print("--- first prompt ---\n" + next(p for _, _, p, _ in jobs if p)[:4000])
        return
    if a.budget_usd is None:
        sys.exit("--budget-usd is required for a real run")
    os.makedirs(a.cache_dir, exist_ok=True)
    os.makedirs(a.out_dir, exist_ok=True)

    lock = threading.Lock()
    state = {"cost": 0.0, "reserved": 0.0, "stopped": False, "tok_in": 0, "tok_out": 0, "calls": 0}
    errors = []

    def one(job):
        pid, v, prompt, key = job
        if prompt is None:
            return {"verdict": "too_long"}
        cp = os.path.join(a.cache_dir, key + ".json")
        if os.path.exists(cp):
            return json.load(open(cp))
        w = (len(prompt) / 2.5 * a.price_in + a.max_tokens * a.price_out) / 1e6
        with lock:
            if state["stopped"] or state["cost"] + state["reserved"] + w > a.budget_usd:
                state["stopped"] = True
                return None
            state["reserved"] += w
        try:
            resp = post(a.base_url.rstrip("/") + "/chat/completions",
                        {"model": a.model, "max_tokens": a.max_tokens, "temperature": 0,
                         "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]},
                        a.timeout)
        except RuntimeError as e:
            with lock:
                state["reserved"] -= w
                errors.append(f"{pid}: {e}")
            return None
        ti, to, _ = usage_of(resp)
        ch = (resp.get("choices") or [{}])[0]
        content = (ch.get("message") or {}).get("content") or ""
        rec = {"pair_id": pid, "model": a.model, "prompt_version": PROMPT_VERSION, "tok_in": ti, "tok_out": to,
               "finish": ch.get("finish_reason"), "content": content[-2000:], "parsed": parse(content)}
        tmp = cp + ".tmp"
        json.dump(rec, open(tmp, "w"))
        os.replace(tmp, cp)
        with lock:
            state["reserved"] -= w
            state["cost"] += (ti * a.price_in + to * a.price_out) / 1e6
            state["tok_in"] += ti
            state["tok_out"] += to
            state["calls"] += 1
        return rec

    t0, out = time.time(), {}
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, j): j for j in jobs}
        for k, fu in enumerate(cf.as_completed(futs), 1):
            out[futs[fu][0]] = fu.result()
            if k % 50 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)}  new calls {state['calls']}  ${state['cost']:.3f}  "
                      f"{(time.time() - t0) / 60:.1f} min  errors {len(errors)}", flush=True)

    lines, counts = [], {}
    for pid, v, prompt, key in jobs:
        rec = out.get(pid)
        if rec is None:
            res = {"verdict": "missing"}
        elif rec.get("verdict") == "too_long":
            res = {"verdict": "too_long"}
        else:
            res = rec.get("parsed") or {"verdict": "unparsed"}
        row = {"pair_id": pid, "label": v.get("label"), "project": v.get("project"), "cve": v.get("cve"),
               "n_chars": int(v.get("n_chars") or len(v["func"])), **res}
        lines.append(row)
        counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1
    with open(os.path.join(a.out_dir, f"{a.name}.jsonl"), "w") as f:
        for row in lines:
            f.write(json.dumps(row) + "\n")
    summ = {"name": a.name, "data": os.path.relpath(a.data, TASK), "model": a.model, "prompt_version": PROMPT_VERSION,
            "seed": a.seed, "pairs": len(jobs), "verdicts": counts,
            "detectable_yes": sum(1 for r in lines if r.get("verdict") == "yes" and r.get("detectable") == "yes"),
            "new_calls": state["calls"], "tokens_in": state["tok_in"], "tokens_out": state["tok_out"],
            "cost_usd_upper_bound": round(state["cost"], 4), "stopped_by_budget": state["stopped"],
            "n_errors": len(errors), "errors": errors[:20], "minutes": round((time.time() - t0) / 60, 1)}
    with open(os.path.join(a.out_dir, f"{a.name}.summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
        f.write("\n")
    print(json.dumps({k: summ[k] for k in ("verdicts", "detectable_yes", "new_calls", "cost_usd_upper_bound",
                                           "stopped_by_budget", "n_errors")}))


if __name__ == "__main__":
    main()
