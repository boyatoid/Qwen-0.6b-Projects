#!/usr/bin/env python3
"""Score the SecVulEval pair benchmark with an API LLM (GLM 5.3 first), one call per function.

Pointwise on purpose: the model sees ONE function and says whether it holds a memory-safety bug,
exactly as our models score functions. It never sees the other side of a pair, so it can't
spot the fix in a diff.

  * Any OpenAI-compatible chat-completions endpoint (--base-url, --model). The API key is not
    read from this repo: the session's network proxy adds it for the host; LLM_API_KEY, if set,
    is sent as the Bearer token instead.
  * Pairs are taken in a fixed shuffled order (--seed), --pairs N keeps the first N. A pilot of
    50 pairs is therefore the start of every larger run, and its answers are reused.
  * Every response is cached in --cache-dir as <sha256(model, mode, prompt version, function)>.json
    before it is used. A rerun or resume never pays for a function twice.
  * --budget-usd is a hard stop: before a call starts, its worst case (its input estimate plus
    --max-tokens of output) is reserved, and no call starts if spent + reserved would pass the
    budget. Cost uses --price-in/--price-out per 1M tokens and counts cached input at full price
    (an upper bound).
  * Output: <out-dir>/<name>_secvul.npy, P(vulnerable) per benchmark row (-1 for rows not scored),
    a JSON summary (tokens, cost, parse failures, ties, length-balanced pair accuracy with 95% CI
    on the pairs scored), and the same accuracy for --compare models on the same pairs. With all
    pairs scored, compare_models.py --data ... --split secvul reads the .npy unchanged.

  # free: show the prompt and the token estimate, no call
  python3 tasks/memsafe/scripts/llm_bench.py --name glm53 --pairs 50 --dry-run
  # pilot through NanoGPT (the model ID picks the reasoning tier)
  python3 tasks/memsafe/scripts/llm_bench.py --name glm53-low --pairs 50 --max-tokens 8000 \\
      --base-url https://nano-gpt.com/api/v1 --model z-ai/glm-5.3 --price-in 0.6 --price-out 1.1 \\
      --budget-usd 1.5
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402

TASK = os.path.dirname(HERE)
BENCH = os.path.join(TASK, "data", "processed", "secvul", "pairs.jsonl")
SCORES = os.path.join(TASK, "reports", "scores")
CLASSES = ["oob", "uaf", "double_free", "null_deref", "int_overflow"]

PROMPT_VERSION = "v1"
SYSTEM = "You are an expert C/C++ security auditor. You answer with JSON only."
USER = """Below is one C/C++ function from an open-source project. Decide whether it contains a \
memory-safety vulnerability: an out-of-bounds read or write (oob), use after free (uaf), double \
free (double_free), NULL pointer dereference (null_deref), or an integer overflow or underflow \
that leads to a memory error (int_overflow). Judge the function as written; assume callers may \
pass any input the signature allows unless the code itself rules it out.

Reply with one JSON object and nothing else:
{{"p_vuln": <probability from 0 to 1 that the function is vulnerable>, "bug_type": "<one of: \
safe, oob, uaf, double_free, null_deref, int_overflow>"}}

```c
{code}
```"""


def thinking_body(provider, mode):
    """Extra request fields that switch the model's reasoning on or off."""
    if provider == "zai":
        return {"thinking": {"type": "enabled" if mode == "on" else "disabled"}}
    if provider == "openrouter":
        return {"reasoning": {"enabled": mode == "on"}}
    return {}  # nanogpt: the model ID picks the tier (z-ai/glm-5.3 = low, z-ai/glm-5.3:thinking = high)


def cache_key(model, mode, func):
    h = hashlib.sha256()
    for part in (model, mode, PROMPT_VERSION, func):
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def parse(content):
    """(p_vuln, bug_type) from the reply, or (None, None)."""
    if not content:
        return None, None
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", content, re.S))):
        try:
            d = json.loads(m.group(0))
            p = float(d["p_vuln"])
        except (ValueError, KeyError, TypeError):
            continue
        if 0.0 <= p <= 1.0:
            t = str(d.get("bug_type", "")).strip().lower()
            return p, (t if t in CLASSES + ["safe"] else None)
    return None, None


def usage_of(resp):
    u = resp.get("usage") or {}
    det = u.get("completion_tokens_details") or {}
    return int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0), int(det.get("reasoning_tokens") or 0)


def post(url, body, timeout, retries=6):
    key = os.environ.get("LLM_API_KEY", "placeholder-the-proxy-adds-the-real-key")
    data = json.dumps(body).encode()
    for k in range(retries):
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + key,
                                              "User-Agent": "memsafe-llm-bench"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            msg = e.read()[:300].decode("utf-8", "replace")
            if e.code in (429, 500, 502, 503, 504) and k < retries - 1:
                time.sleep(min(60, 2 ** k * 2))
                continue
            raise RuntimeError(f"HTTP {e.code}: {msg}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if k < retries - 1:
                time.sleep(min(60, 2 ** k * 2))
                continue
            raise RuntimeError(f"network: {e}") from None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="score file name, e.g. glm53-nothink")
    ap.add_argument("--data", default=BENCH)
    ap.add_argument("--pairs", type=int, default=None, help="first N pairs of the fixed shuffled order (default: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-url", default="https://api.z.ai/api/paas/v4")
    ap.add_argument("--model", default="glm-5.3")
    ap.add_argument("--provider", choices=["zai", "openrouter", "nanogpt", "plain"], default=None,
                    help="how to switch reasoning on/off (default: from --base-url)")
    ap.add_argument("--thinking", choices=["on", "off"], default="off")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="output cap per call (default 300 without thinking, 8000 with)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--price-in", type=float, default=1.40, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=4.40, help="USD per 1M output tokens")
    ap.add_argument("--budget-usd", type=float, default=None, help="hard stop (required unless --dry-run)")
    ap.add_argument("--cache-dir", default=os.path.join(TASK, "data", "teacher_cache", "secvul"))
    ap.add_argument("--out-dir", default=SCORES)
    ap.add_argument("--compare", nargs="*", default=["enc-mut-cur-s42", "enc-bal-ctrl-s42", "qwen-pv", "tfidf-mut"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    provider = a.provider or ("zai" if "z.ai" in a.base_url or "bigmodel" in a.base_url
                              else "openrouter" if "openrouter" in a.base_url
                              else "nanogpt" if "nano-gpt" in a.base_url else "plain")
    max_tokens = a.max_tokens or (8000 if a.thinking == "on" else 300)

    with open(a.data, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    pairs = M.pairs_of(rows)
    order = np.random.default_rng(a.seed).permutation(len(pairs))
    chosen = [pairs[k] for k in order[: a.pairs or len(pairs)]]
    idx = sorted({i for pr in chosen for i in pr})
    n_chars = sum(len(rows[i]["func"]) for i in idx)
    prompt_chars = len(SYSTEM) + len(USER) - len("{code}")
    est_in = (n_chars / 3.3 + len(idx) * prompt_chars / 3.5) / 1e6
    print(f"{len(chosen)} pairs, {len(idx)} functions, ~{est_in:.2f}M input tokens "
          f"(~${est_in * a.price_in:.2f} input at ${a.price_in}/M); provider {provider}, thinking {a.thinking}")
    if a.dry_run:
        print("--- prompt for the first function ---")
        print(SYSTEM)
        print(USER.format(code=rows[idx[0]]["func"])[:1500])
        print("--- extra request fields:", thinking_body(provider, a.thinking))
        return
    if a.budget_usd is None:
        sys.exit("--budget-usd is required for a real run")

    os.makedirs(a.cache_dir, exist_ok=True)
    url = a.base_url.rstrip("/") + "/chat/completions"
    lock = threading.Lock()
    state = {"cost": 0.0, "reserved": 0.0, "stopped": False, "new_calls": 0}

    def worst_case(i):
        return ((len(rows[i]["func"]) + prompt_chars) / 2.5 * a.price_in + max_tokens * a.price_out) / 1e6

    def path_of(i):
        return os.path.join(a.cache_dir, cache_key(a.model, a.thinking, rows[i]["func"]) + ".json")

    def cost(rec):
        pin, pout, _ = usage_of(rec["response"])
        return (pin * a.price_in + pout * a.price_out) / 1e6

    def truncated_below_cap(rec):
        """A cached answer cut off by a lower --max-tokens than this run's: ask again."""
        ch = (rec["response"].get("choices") or [{}])[0]
        return ch.get("finish_reason") == "length" and rec.get("max_tokens", 8000) < max_tokens

    def run(i):
        p = path_of(i)
        if os.path.exists(p):
            rec = json.load(open(p))
            if not truncated_below_cap(rec):
                return rec
        w = worst_case(i)
        with lock:
            if state["stopped"] or state["cost"] + state["reserved"] + w > a.budget_usd:
                state["stopped"] = True
                return None
            state["reserved"] += w
        body = {"model": a.model, "temperature": a.temperature, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": USER.format(code=rows[i]["func"])}]}
        body.update(thinking_body(provider, a.thinking))
        try:
            resp = post(url, body, a.timeout)
        except RuntimeError:
            with lock:
                state["reserved"] -= w
            raise
        rec = {"id": rows[i]["id"], "model": a.model, "thinking": a.thinking, "prompt_version": PROMPT_VERSION,
               "max_tokens": max_tokens, "response": resp}
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rec, f)
        os.replace(tmp, p)
        c = cost(rec)
        with lock:
            state["cost"] += c
            state["reserved"] -= w
            state["new_calls"] += 1
            if state["new_calls"] % 25 == 0:
                print(f"  {state['new_calls']} new calls, ${state['cost']:.2f} spent", flush=True)
        return rec

    recs, errors = {}, []
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run, i): i for i in idx}
        for fu in cf.as_completed(futs):
            i = futs[fu]
            try:
                r = fu.result()
            except RuntimeError as e:
                errors.append(f"{rows[i]['id']}: {e}")
                continue
            if r is not None:
                recs[i] = r

    s = np.full(len(rows), -1.0)
    tok_in = tok_out = tok_reason = 0
    total_cost, billed, fails, types, finish, served = 0.0, 0.0, 0, {}, {}, {}
    for i, r in recs.items():
        ch = (r["response"].get("choices") or [{}])[0]
        p, t = parse((ch.get("message") or {}).get("content"))
        fr = ch.get("finish_reason")
        finish[fr] = finish.get(fr, 0) + 1
        sv = str(r["response"].get("provider") or r["response"].get("model") or "?")
        served[sv] = served.get(sv, 0) + 1
        if p is None:
            fails += 1
            p = 0.5  # unparseable answer: a coin flip, counted in parse_failures
        s[i] = p
        types[t or "unknown"] = types.get(t or "unknown", 0) + 1
        pin, pout, prs = usage_of(r["response"])
        tok_in, tok_out, tok_reason = tok_in + pin, tok_out + pout, tok_reason + prs
        total_cost += cost(r)
        billed += float((r["response"].get("usage") or {}).get("cost") or 0)  # NanoGPT reports the billed cost

    done = [pr for pr in chosen if s[pr[0]] >= 0 and s[pr[1]] >= 0]
    summary = {"name": a.name, "model": a.model, "base_url": a.base_url, "thinking": a.thinking,
               "prompt_version": PROMPT_VERSION, "seed": a.seed, "pairs_requested": len(chosen),
               "pairs_scored": len(done), "functions_scored": len(recs), "new_calls": state["new_calls"],
               "stopped_by_budget": state["stopped"], "errors": errors[:20], "n_errors": len(errors),
               "parse_failures": fails, "finish_reasons": finish, "served_by": served, "bug_types": types,
               "tokens": {"input": tok_in, "output": tok_out, "reasoning": tok_reason,
                          "per_function_mean": {"input": round(tok_in / max(1, len(recs))),
                                                "output": round(tok_out / max(1, len(recs)))}},
               "cost_usd_upper_bound": round(total_cost, 4),
               "cost_usd_billed_reported": round(billed, 4),
               "price_per_1m": {"input": a.price_in, "output": a.price_out}}
    if done:
        full_cost = total_cost / len(recs) * len({i for pr in pairs for i in pr})
        summary["projected_full_benchmark_usd"] = round(full_cost, 2)
        g = M.len_groups(rows, done)
        res = {}
        for n, sc in [(a.name, s)] + [(m, np.load(os.path.join(SCORES, f"{m}_secvul.npy")).astype(float))
                                       for m in a.compare if os.path.exists(os.path.join(SCORES, f"{m}_secvul.npy"))]:
            sc = sc if sc.ndim == 1 else sc[:, 1:].sum(1)
            v, f_ = sc[[x for x, _ in done]], sc[[y for _, y in done]]
            ent = {"ties": round(float(np.mean(v == f_)), 4)}
            if len(g[0]) and len(g[1]):
                bal, acc = M.pair_len_balanced(sc, done, g)
                ent.update({"balanced": round(bal, 4), "ci95": M.len_balanced_ci(acc, g),
                            "buggy_shorter": round(float(acc[g[0]].mean()), 4),
                            "buggy_longer": round(float(acc[g[1]].mean()), 4)})
            res[n] = ent
        summary["same_pairs"] = {"buggy_shorter": int(len(g[0])), "buggy_longer": int(len(g[1])), "models": res}

    os.makedirs(a.out_dir, exist_ok=True)
    np.save(os.path.join(a.out_dir, f"{a.name}_secvul.npy"), s.astype(np.float32))
    with open(os.path.join(a.out_dir, f"{a.name}_secvul.summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
        f.write("\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
