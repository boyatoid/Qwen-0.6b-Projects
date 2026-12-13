#!/usr/bin/env python3
"""Phase 4: Qwen3-0.6B (LoRA) as a 6-class memory-bug classifier.

A classification head (AutoModelForSequenceClassification), not generation:
one forward pass per function window gives P(vulnerable) = 1 - P(safe) and a
bug type. Ported from the Spam-Or-Ham train_qwen.py (hand-written loop, LoRA,
fp16 autocast on T4, best-epoch restore, --smoke), with what this task needs:

Sampling (fresh every epoch, shuffled: PrimeVul files list vulnerable rows first)
  * every PrimeVul vulnerable function
  * its patched twin, kept in the SAME micro-batch as a pair unit
  * --neg-ratio x (#vulnerable) random unpaired safe functions
  * optionally Juliet (clean or shortcut), at most --juliet-cap x (#PrimeVul
    vulnerable) vulnerable Juliet rows, keeping Juliet's own safe ratio
  * --train primevul+megavul: MegaVul's pairs and safe functions
    (build_megavul_train.py) join PrimeVul's; --train-frac f keeps a fraction f of
    the vulnerable units (learning curve); --train primevul+megavul1 keeps only the MegaVul
    pairs whose fix commit changed one function (reports/megavul.md)
  * --train mutations: synthetic bug pairs injected into real safe functions
    (mutate_c.py), PrimeVul train's safe functions as negatives, no real vulnerable
    function; --model <saved run>/model continues from such a run (curriculum stage 2);
    for the decoder, --init-adapter <saved run>/adapter continues from its LoRA adapter + head
  * --short-first N: epoch 1 uses only units of at most N chars (negatives too)
Loss
  * cross-entropy over the 6 classes (bug classes sqrt-inverse-frequency weighted)
  * + --pair-loss x softplus(-(s_vuln - s_patched)) over pairs, where
    s = logsumexp(bug logits) - safe logit. This is the term that targets
    pair accuracy, the metric no Phase 3 baseline could lift above 0.5.
Long functions (18% of vulnerable train functions exceed 2048 tokens)
  * train: a pair's window is centred on the region where the two sides differ
    (common token prefix/suffix stripped); other long functions get a random
    window each epoch
  * eval: sliding windows (--stride), P(vulnerable) max-pooled over windows
Batching: micro-batches packed to --tokens-per-batch padded tokens (length
bucketed), grouped into optimizer steps of >= --tokens-per-step real tokens.

Model selection: per epoch on a fixed valid subset (all pairs, all vulnerable,
--val-neg random safe) by mean(pair_acc, auc) (--select mean, the default), or by pair_acc
with auc only breaking ties (--select pair, the rule for every run after the encoder base
comparison, which showed the mean rewards the length shortcut), or by LENGTH-BALANCED pair_acc
(--select balanced, the rule since reports/signal.md showed raw pair_acc rewards "the shorter
side is buggy"; see metrics.pair_len_balanced). Every epoch logs val_pair_bal whatever the
rule. Final numbers come from
metrics.evaluate() on the FULL valid (threshold) and test sets, so they are
directly comparable with reports/baselines.json.

Training-signal options (all off by default; a default run is unchanged):
  * --neg-sampling matched: each vulnerable function's negatives come from the SAME project,
    drawn from the 32 safe functions nearest to it in length (log chars). Random negatives are
    ~4.7x shorter than vulnerable functions, so they teach "long = vulnerable".
  * --neg-sampling mixed: half the negatives matched as above, half random. Matched alone
    wrecks population ranking (AUC 0.56); mixed is meant to keep it.
  * --rename-ids P: with probability P per training unit, rename identifiers (c_rename.py);
    a buggy/patched pair shares one mapping. Never applied at evaluation.
  * --line-loss L: an auxiliary token head on the last hidden state, trained with BCE on the
    vulnerable side of each pair: tokens the fix changed (difflib on token ids) are positive.
    Saved as token_head.pt. The function score is unchanged.

Encoder tier (--arch encoder; use train_encoder.py, which sets its defaults): the same
sampling, losses, windows, packing, selection and evaluation, so the two tiers differ only in
the model. UniXcoder (RoBERTa, 125M) fully fine-tuned; each window is wrapped as
<s> <encoder-only> </s> code </s> and always carries the padding mask (attention is
bidirectional); the whole model is saved instead of an adapter.

Outputs (<out>/<tag>/): metrics.json as {tag: result} (feeds
compare_models.py --extra-results), <tag>_{valid,test}.npy scores,
<tag>_test_types.json, history, and the LoRA adapter (incl. the score head).

Examples
  python3 tasks/memsafe/scripts/train_qwen.py --smoke                 # CPU check
  python3 tasks/memsafe/scripts/train_qwen.py --tag qwen-pv
  python3 tasks/memsafe/scripts/train_qwen.py --train primevul+juliet --tag qwen-pv-juliet
  python3 tasks/memsafe/scripts/train_qwen.py --train primevul+juliet --juliet-variant shortcut \
      --tag qwen-pv-juliet-shortcut
"""
import argparse
import collections
import json
import hashlib
import math
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import c_rename  # noqa: E402
import metrics as M  # noqa: E402
from classes import CLASSES  # noqa: E402

DATA = os.path.normpath(os.path.join(HERE, "..", "data", "processed"))
CI = {c: i for i, c in enumerate(CLASSES)}
SAFE = CI["safe"]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load(root, rel):
    with open(os.path.join(root, rel), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def hms(s):
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


# ----------------------------------------------------------------- windows

def diff_window(a, b, L):
    """Start offsets for windows of length L on token lists a, b, centred on where they differ."""
    n = min(len(a), len(b))
    p = 0
    while p < n and a[p] == b[p]:
        p += 1
    q = 0
    while q < n - p and a[-1 - q] == b[-1 - q]:
        q += 1

    def start(x):
        if len(x) <= L:
            return 0
        c = (p + len(x) - q) // 2
        return max(0, min(c - L // 2, len(x) - L))
    return start(a), start(b)


def changed_mask(a, b):
    """0/1 per token of a: 1 where a differs from b (difflib on the middle part left after the
    common prefix/suffix). Where b only inserts tokens (a missing check), the two tokens of a
    around the insertion point are marked."""
    import difflib
    n = min(len(a), len(b))
    p = 0
    while p < n and a[p] == b[p]:
        p += 1
    q = 0
    while q < n - p and a[-1 - q] == b[-1 - q]:
        q += 1
    mask = [0] * len(a)
    ma, mb = a[p:len(a) - q], b[p:len(b) - q]
    for tag, i1, i2, _, _ in difflib.SequenceMatcher(None, ma, mb, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            for i in range(p + i1, p + i2):
                mask[i] = 1
        elif tag == "insert":
            for i in (p + i1 - 1, p + i1):
                if 0 <= i < len(a):
                    mask[i] = 1
    return mask


def eval_windows(ids, L, stride):
    if len(ids) <= L:
        return [ids]
    starts = list(range(0, len(ids) - L + 1, stride))
    if starts[-1] != len(ids) - L:
        starts.append(len(ids) - L)
    return [ids[s:s + L] for s in starts]


# ----------------------------------------------------------------- epoch plan

def pack(units, tokens_per_batch, rng, bucket=256):
    """units: list of lists of (ids, label). Returns micro-batches (lists of units), shuffled."""
    rng.shuffle(units)
    batches = []
    for i in range(0, len(units), bucket):
        chunk = sorted(units[i:i + bucket], key=lambda u: max(len(x[0]) for x in u))
        cur, cur_len, cur_n = [], 0, 0
        for u in chunk:
            ul = max(len(x[0]) for x in u)
            nl, nn = max(cur_len, ul), cur_n + len(u)
            if cur and nl * nn > tokens_per_batch:
                batches.append(cur)
                cur, nl, nn = [], ul, len(u)
            cur.append(u)
            cur_len, cur_n = nl, nn
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches


def group_steps(batches, tokens_per_step):
    steps, cur, t = [], [], 0
    for b in batches:
        cur.append(b)
        t += sum(len(x[0]) for u in b for x in u)
        if t >= tokens_per_step:
            steps.append(cur)
            cur, t = [], 0
    if cur:
        steps.append(cur)
    return steps


# ----------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arch", default="decoder", choices=["decoder", "encoder"],
                    help="decoder: causal LM + LoRA (Qwen). encoder: bidirectional encoder, full "
                         "fine-tune, <s> <encoder-only> </s> code </s> windows (train_encoder.py)")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--train", default="primevul",
                    choices=["primevul", "primevul+juliet", "juliet", "primevul+megavul",
                             "primevul+megavul1", "mutations"],
                    help="primevul+megavul: add data/processed/megavul/train.jsonl "
                         "(build_megavul_train.py) to PrimeVul train: its pairs, and its safe "
                         "functions to the negative pool. primevul+megavul1: the same, but only the "
                         "MegaVul pairs whose fix commit changed one function (labelled the way "
                         "PrimeVul's are; reports/megavul.md). mutations: the synthetic bug pairs "
                         "of data/processed/mutations/train.jsonl (mutate_c.py) with PrimeVul "
                         "train's safe functions as the negative pool, and no real vulnerable "
                         "function")
    ap.add_argument("--short-first", type=int, default=0,
                    help="curriculum: in epoch 1 keep only training units whose (vulnerable) "
                         "function has at most N chars, negatives drawn from safe functions of at "
                         "most N chars at the same ratio; every later epoch uses everything")
    ap.add_argument("--verified-pairs", nargs="+", default=None,
                    help="jsonl files from verify_pairs.py: drop every training pair (both sides) "
                         "whose verdict is not in --verified-keep; pairs not in the files stay")
    ap.add_argument("--verified-keep", default="yes,too_long",
                    help="comma-separated verdicts to keep with --verified-pairs")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="keep this fraction of the vulnerable training units (pairs and unpaired "
                         "vulnerable functions), drawn once with seed 1000+--seed; every safe "
                         "function stays in the pool (learning curve)")
    ap.add_argument("--juliet-variant", default="clean", choices=["clean", "shortcut"])
    ap.add_argument("--juliet-cap", type=float, default=1.0)
    ap.add_argument("--neg-ratio", type=float, default=8.0)
    ap.add_argument("--pair-loss", type=float, default=1.0)
    ap.add_argument("--type-weight", default="sqrt", choices=["sqrt", "none"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--stride", type=int, default=1792)
    ap.add_argument("--tokens-per-batch", type=int, default=8192)
    ap.add_argument("--tokens-per-step", type=int, default=32768)
    ap.add_argument("--eval-tokens-per-batch", type=int, default=16384)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="encoder: turn gradient checkpointing on (it is off by default there)")
    ap.add_argument("--pad-mask", action="store_true",
                    help="pass the padding attention mask (old behaviour). Default: no mask, which is "
                         "exact for right padding + causal attention and keeps SDPA off its math kernel")
    ap.add_argument("--val-neg", type=int, default=3000)
    ap.add_argument("--select", default="mean", choices=["mean", "pair", "balanced"],
                    help="best-epoch rule on the valid subset: mean(auc, pair_acc); pair_acc, or "
                         "length-balanced pair_acc (balanced), with auc only breaking ties")
    ap.add_argument("--neg-sampling", default="random", choices=["random", "matched", "mixed"],
                    help="matched: negatives from the same project, nearest in length; "
                         "mixed: half matched, half random")
    ap.add_argument("--rename-ids", type=float, default=0.0,
                    help="probability per training unit of identifier renaming (c_rename.py)")
    ap.add_argument("--line-loss", type=float, default=0.0,
                    help="weight of the token-level auxiliary loss on fix-changed tokens")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="stop each epoch after N optimizer steps (GPU probe runs)")
    ap.add_argument("--eval-limit", type=int, default=None,
                    help="score only a subset of valid/test (probe runs; NOT comparable)")
    ap.add_argument("--no-boot", action="store_true")
    ap.add_argument("--no-save-adapter", action="store_true")
    ap.add_argument("--init-adapter", default=None, metavar="DIR",
                    help="decoder only: start from a saved LoRA adapter + score head "
                         "(<run>/adapter) instead of a fresh LoRA, e.g. curriculum stage 2")
    ap.add_argument("--epoch-offset", type=int, default=0, metavar="K",
                    help="epoch i draws its negatives and batches as epoch i+K would: with "
                         "--init-adapter, continue a run without repeating its first epochs' sample "
                         "(the LR schedule and optimizer state still restart)")
    ap.add_argument("--smoke-save", action="store_true",
                    help="with --smoke, still save the adapter/model (to test --init-adapter)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny subsets, 1 epoch, max_len 128, r=4: end-to-end check on CPU")
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if a.smoke:
        a.epochs, a.max_len, a.stride, a.lora_r, a.lora_alpha = 1, 128, 96, 4, 8
        a.tokens_per_batch, a.tokens_per_step, a.eval_tokens_per_batch = 1024, 2048, 2048
        a.no_save_adapter = not a.smoke_save
        log("SMOKE MODE: tiny subsets, 1 epoch, max_len=128, r=4")
    if a.init_adapter and a.arch == "encoder":
        sys.exit("--init-adapter is for the decoder; an encoder continues with --model <run>/model")
    if a.neg_sampling != "random" and a.train == "juliet":
        sys.exit(f"--neg-sampling {a.neg_sampling} needs PrimeVul training data")
    enc = a.arch == "encoder"
    tag = a.tag or ("smoke" if a.smoke else ("enc-" if enc else "qwen-") + a.train.replace("+", "-"))
    od = os.path.join(a.out, tag)
    os.makedirs(od, exist_ok=True)

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    amp = None
    if dev.startswith("cuda"):
        torch.cuda.manual_seed_all(a.seed)
        cap = torch.cuda.get_device_capability(dev)
        amp = torch.bfloat16 if cap[0] >= 8 else torch.float16  # T4 (7.5) -> fp16
        log(f"device {dev}: {torch.cuda.get_device_name(dev)} cap={cap} -> {amp}")
        if not a.pad_mask and not enc:  # an encoder attends both ways: it always needs the mask
            # The first Kaggle probe trained at ~1.1k tok/s and OOM'd at 16k tokens/batch inside SDPA
            # allocating a full (n, heads, L, L) matrix: the math kernel. Two causes, both fixed here:
            #  * the padding mask (not needed: see forward());
            #  * with no mask, transformers passes enable_gqa=True, which only the flash kernel
            #    supports, and flash needs cap >= 8. On a T4, repeat the KV heads instead.
            if cap[0] < 8:
                import transformers.integrations.sdpa_attention as _sdpa
                _sdpa.use_gqa_in_sdpa = lambda *args, **kw: False
            # never fall back to the math kernel silently: an ineligible call now raises at once
            torch.backends.cuda.enable_math_sdp(False)
            log("sdpa: no padding mask, math kernel disabled"
                + ("; GQA via repeat_kv (no flash kernel below cap 8)" if cap[0] < 8 else ""))
    else:
        log("device: cpu (fine for --smoke, far too slow for a real run)")

    # ------------------------------------------------------------- data
    pv_tr = load(a.data, "primevul/train.jsonl") if a.train != "juliet" else []
    if "megavul" in a.train:
        mv_tr = load(a.data, "megavul/train.jsonl")
        if a.train == "primevul+megavul1":  # pairs from fix commits that changed one function only
            per_commit = collections.Counter(str(x["commit_id"]).lower() for x in mv_tr
                                             if x["target"] == 1 and x["pair_id"])
            n0 = len(mv_tr)
            drop = {x["pair_id"] for x in mv_tr if x["target"] == 1 and x["pair_id"]
                    and per_commit[str(x["commit_id"]).lower()] > 1}
            mv_tr = [x for x in mv_tr if x["pair_id"] not in drop]
            log(f"MegaVul 1-function commits: dropped {len(drop):,} pairs ({n0 - len(mv_tr):,} rows)")
        log(f"MegaVul: {len(mv_tr):,} rows ({sum(x['target'] for x in mv_tr):,} vulnerable) added to train")
        pv_tr = pv_tr + mv_tr
    if a.train == "mutations":
        mu = load(a.data, "mutations/train.jsonl")
        pv_tr = mu + [x for x in pv_tr if x["target"] == 0 and not x["pair_id"]]
        log(f"mutations: {len(mu) // 2:,} synthetic pairs; negatives from {len(pv_tr) - len(mu):,} "
            f"PrimeVul train safe functions; no real vulnerable function")
    if a.verified_pairs:  # cleaned labels: keep the pairs an LLM check confirmed (PLAN.md, next round)
        keep_v = set(a.verified_keep.split(","))
        verdict = {}
        for vp in a.verified_pairs:
            with open(vp, encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    verdict[d["pair_id"]] = d["verdict"]
        drop = {x["pair_id"] for x in pv_tr if x["pair_id"] and x["pair_id"] in verdict
                and verdict[x["pair_id"]] not in keep_v}
        n_p = len({x["pair_id"] for x in pv_tr if x["pair_id"]})
        pv_tr = [x for x in pv_tr if x["pair_id"] not in drop]
        log(f"--verified-pairs: dropped {len(drop):,} of {n_p:,} training pairs (kept verdicts {sorted(keep_v)}; "
            f"{sum(1 for x in pv_tr if x['pair_id'] and x['pair_id'] not in verdict) // 2:,} kept pairs were not checked)")
    va = load(a.data, "primevul/valid.jsonl")
    te = load(a.data, "primevul/test.jsonl")
    ju_tr, ju_va = [], []
    if "juliet" in a.train:
        ju_tr = load(a.data, f"juliet/{a.juliet_variant}/train.jsonl")
        ju_va = load(a.data, f"juliet/{a.juliet_variant}/valid.jsonl")

    def subset_eval(rows, n_pairs, n_neg, seed):
        r = random.Random(seed)
        pairs = M.pairs_of(rows)
        r.shuffle(pairs)
        keep = {i for p in pairs[:n_pairs] for i in p}
        vul = [i for i, x in enumerate(rows) if x["target"] == 1 and i not in keep]
        neg = [i for i, x in enumerate(rows) if x["target"] == 0 and i not in keep]
        keep |= set(r.sample(vul, min(len(vul), n_pairs // 2)))
        keep |= set(r.sample(neg, min(len(neg), n_neg)))
        return [rows[i] for i in sorted(keep)]

    if a.smoke:
        r = random.Random(0)
        pvp = collections.defaultdict(list)
        for x in pv_tr:
            if x["pair_id"]:
                pvp[x["pair_id"]].append(x)
        pids = sorted(k for k, v in pvp.items() if len(v) == 2)
        r.shuffle(pids)
        safe = [x for x in pv_tr if x["target"] == 0 and not x["pair_id"]]
        pv_tr = [x for k in pids[:12] for x in pvp[k]] + r.sample(safe, 200)
        va, te = subset_eval(va, 4, 8, 1), subset_eval(te, 4, 8, 2)
        ju_tr, ju_va = ju_tr[:400], ju_va[:60]
    elif a.eval_limit:
        va = subset_eval(va, a.eval_limit // 8, a.eval_limit, 1)
        te = subset_eval(te, a.eval_limit // 8, a.eval_limit, 2)

    if a.train_frac < 1.0:
        r = random.Random(1000 + a.seed)
        pids = sorted({x["pair_id"] for x in pv_tr if x["pair_id"]})
        single = [i for i, x in enumerate(pv_tr) if x["target"] == 1 and not x["pair_id"]]
        keep_p = set(r.sample(pids, round(a.train_frac * len(pids))))
        keep_s = set(r.sample(single, round(a.train_frac * len(single))))
        pv_tr = [x for i, x in enumerate(pv_tr)
                 if ((x["pair_id"] in keep_p) if x["pair_id"] else (x["target"] == 0 or i in keep_s))]
        log(f"--train-frac {a.train_frac}: kept {len(keep_p)}/{len(pids)} pair ids and "
            f"{len(keep_s)}/{len(single)} unpaired vulnerable; all safe functions")
    pv_vul = [x for x in pv_tr if x["target"] == 1]
    pv_pairs = collections.defaultdict(dict)
    for x in pv_tr:
        if x["pair_id"]:
            pv_pairs[x["pair_id"]][x["target"]] = x
    pv_pairs = {k: v for k, v in pv_pairs.items() if 0 in v and 1 in v}
    paired_vul = {id(v[1]) for v in pv_pairs.values()}
    pv_single_vul = [x for x in pv_vul if id(x) not in paired_vul]
    pv_safe = [x for x in pv_tr if x["target"] == 0 and not x["pair_id"]]
    ju_v = [x for x in ju_tr if x["target"] == 1]
    ju_s = [x for x in ju_tr if x["target"] == 0]
    n_anchor = len(pv_vul) or len(ju_v)
    n_neg = min(len(pv_safe), int(a.neg_ratio * len(pv_vul)))
    n_ju_v = min(len(ju_v), int(a.juliet_cap * n_anchor)) if a.train == "primevul+juliet" else len(ju_v)
    n_ju_s = min(len(ju_s), round(n_ju_v * len(ju_s) / max(1, len(ju_v))))
    log(f"train pool: PrimeVul {len(pv_pairs)} pairs + {len(pv_single_vul)} unpaired vulnerable "
        f"+ {n_neg}/{len(pv_safe)} safe per epoch; Juliet[{a.juliet_variant if ju_tr else '-'}] "
        f"{n_ju_v} vulnerable + {n_ju_s} safe per epoch")
    val_sel = subset_eval(va, 10 ** 9, a.val_neg, 3) if not a.smoke else va
    log(f"eval: valid {len(va)} rows ({sum(x['target'] for x in va)} vulnerable), "
        f"test {len(te)} ({sum(x['target'] for x in te)}), per-epoch selection subset {len(val_sel)}")

    # class weights: safe 1; bug classes sqrt-inverse-frequency, mean weight over bug rows = 1
    cnt = collections.Counter(x["label"] for x in pv_vul)
    cnt.update(collections.Counter(x["label"] for x in ju_v[:n_ju_v]) if ju_v else {})
    w = torch.ones(len(CLASSES))
    if a.type_weight == "sqrt" and cnt:
        raw = {c: cnt[c] ** -0.5 for c in cnt}
        z = sum(cnt.values()) / sum(cnt[c] * raw[c] for c in cnt)
        for c in cnt:
            w[CI[c]] = raw[c] * z
    log("class weights " + " ".join(f"{c}={w[i]:.2f}" for i, c in enumerate(CLASSES)))

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    # encoder windows are wrapped as UniXcoder's encoder-only mode expects:
    # <s> <encoder-only> </s> code </s>  (a decoder sees the bare code tokens)
    pre, post = [], []
    if enc:
        pre = [tok.cls_token_id]
        mode = tok.convert_tokens_to_ids("<encoder-only>")
        if mode is not None and mode != tok.unk_token_id:
            pre += [mode, tok.sep_token_id]
        post = [tok.sep_token_id]
    LW = a.max_len - len(pre) - len(post)  # code tokens per window
    if a.stride > LW:
        sys.exit(f"--stride {a.stride} exceeds the window's {LW} code tokens: windows would skip code")
    cache, mask_cache = {}, {}

    def tok_texts(texts):
        out = []
        for i in range(0, len(texts), 2000):
            out += tok(texts[i:i + 2000], add_special_tokens=False)["input_ids"]
        return out

    # --neg-sampling matched: per project, safe functions sorted by log length
    MATCH_K = 32
    if a.neg_sampling in ("matched", "mixed"):
        import bisect

        def nchars(x):
            return x.get("n_chars") or len(x["func"])

        def index(rows):
            rows = sorted(rows, key=nchars)
            return [math.log1p(nchars(x)) for x in rows], rows
        by_proj = collections.defaultdict(list)
        for x in pv_safe:
            by_proj[x["project"]].append(x)
        idx_proj = {k: index(v) for k, v in by_proj.items() if len(v) >= MATCH_K}
        idx_all = index(pv_safe)

    def matched_negs(r, count=None):
        """`count` (default n_neg) negatives, spread evenly over the vulnerable functions: each
        from the same project (else from all projects), uniformly among the MATCH_K nearest in
        log length."""
        count = n_neg if count is None else count
        k_each, extra = divmod(count, len(pv_vul))
        extra = set(r.sample(range(len(pv_vul)), extra))
        out, same, ratio = [], 0, []
        for i, v in enumerate(pv_vul):
            keys, rows = idx_proj.get(v["project"], idx_all)
            lv = math.log1p(nchars(v))
            j = bisect.bisect_left(keys, lv)
            lo = max(0, min(j - MATCH_K // 2, len(keys) - MATCH_K))
            hi = min(len(keys), lo + MATCH_K)
            for _ in range(k_each + (i in extra)):
                x = rows[r.randrange(lo, hi)]
                out.append(x)
                same += x["project"] == v["project"]
                ratio.append(nchars(x) / max(1, nchars(v)))
        log(f"matched negatives: {len(out):,} ({len({id(x) for x in out}):,} distinct), "
            f"same project {same / max(1, len(out)):.1%}, median length ratio neg/vulnerable "
            f"{float(np.median(ratio)):.2f}")
        return out

    def ids_of(rows):
        need = [x for x in rows if x["id"] not in cache]
        for i in range(0, len(need), 2000):
            ch = need[i:i + 2000]
            for x, ids in zip(ch, tok([x["func"] for x in ch], add_special_tokens=False)["input_ids"]):
                cache[x["id"]] = ids
        return [cache[x["id"]] for x in rows]

    def epoch_units(ep):
        r = random.Random(a.seed * 1000 + ep)
        rr = random.Random(a.seed * 7919 + ep)  # renaming only: the sampling draws stay the same
        L = LW
        units = []
        keys = sorted(pv_pairs)
        short = a.short_first and ep == 0
        if short:
            keys = [k for k in keys if pv_pairs[k][1]["n_chars"] <= a.short_first]
        ren = {k for k in keys if a.rename_ids > 0 and rr.random() < a.rename_ids}
        if ren:  # a pair shares one mapping, so the two sides still differ only where the fix did
            texts = []
            for k in keys:
                if k in ren:
                    texts += c_rename.rename_group([pv_pairs[k][1]["func"], pv_pairs[k][0]["func"]], rr)
            rids = iter(tok_texts(texts))
        n_pos = n_lab = 0
        for k in keys:
            v, p = pv_pairs[k][1], pv_pairs[k][0]
            vi, pi = (next(rids), next(rids)) if k in ren else ids_of([v, p])
            sv, sp = diff_window(vi, pi, L)
            vu = (vi[sv:sv + L], CI[v["label"]])
            if a.line_loss > 0:
                if k in ren:
                    mk = changed_mask(vi, pi)
                else:
                    if k not in mask_cache:
                        mask_cache[k] = changed_mask(vi, pi)
                    mk = mask_cache[k]
                vu = vu + (mk[sv:sv + L],)
                n_pos += sum(vu[2]); n_lab += len(vu[2])
            units.append([vu, (pi[sp:sp + L], SAFE)])
        if short:  # curriculum epoch: short units only, negatives at the usual ratio
            sv_ = [x for x in pv_single_vul if x["n_chars"] <= a.short_first]
            pool = [x for x in pv_safe if x["n_chars"] <= a.short_first]
            k_neg = min(len(pool), int(a.neg_ratio * (len(keys) + len(sv_))))
            negs = r.sample(pool, k_neg)
            log(f"short-first epoch 1 (<= {a.short_first} chars): {len(keys):,} pairs, "
                f"{len(sv_):,} unpaired vulnerable, {k_neg:,} negatives")
        elif a.neg_sampling == "random":
            negs = r.sample(pv_safe, n_neg)
        elif a.neg_sampling == "matched":
            negs = matched_negs(r)
        else:  # mixed: half matched, half random (the random half may repeat a matched row)
            n_m = n_neg // 2
            negs = matched_negs(r, n_m) + r.sample(pv_safe, n_neg - n_m)
            log(f"mixed negatives: {n_m:,} matched + {n_neg - n_m:,} random")
        singles = ([x for x in pv_single_vul if x["n_chars"] <= a.short_first] if short
                   else pv_single_vul) + negs
        if ju_tr:
            singles += r.sample(ju_v, n_ju_v) + r.sample(ju_s, n_ju_s)
        sids = ids_of(singles)
        n_ren = len(ren)
        if a.rename_ids > 0:
            idx = [i for i in range(len(singles)) if rr.random() < a.rename_ids]
            new = tok_texts([c_rename.rename_group([singles[i]["func"]], rr)[0] for i in idx])
            for i, ids in zip(idx, new):
                sids[i] = ids
            n_ren += len(idx)
        for x, ids in zip(singles, sids):
            s = r.randint(0, len(ids) - L) if len(ids) > L else 0
            units.append([(ids[s:s + L], CI[x["label"]])])
        for x in singles:  # keep the cache to PrimeVul pairs (reused every epoch)
            cache.pop(x["id"], None)
        if a.rename_ids > 0:
            log(f"epoch {ep + 1} units: {n_ren:,} of {len(units):,} renamed ({n_ren / len(units):.1%})")
        if a.line_loss > 0:
            log(f"epoch {ep + 1} line labels: {n_pos:,} of {n_lab:,} tokens changed by the fix "
                f"({n_pos / max(1, n_lab):.2%})")
        return units

    # ------------------------------------------------------------- model
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=len(CLASSES), dtype=torch.float32, attn_implementation="sdpa")
    model.config.pad_token_id = tok.pad_token_id
    hidden_size = model.config.hidden_size
    model.config.use_cache = False
    model.config.id2label = dict(enumerate(CLASSES))
    model.config.label2id = CI
    if a.init_adapter:  # continue from a saved adapter: its LoRA weights and score head
        from peft import PeftModel
        with open(os.path.join(a.init_adapter, "adapter_config.json")) as f:
            acfg = json.load(f)
        if acfg.get("base_model_name_or_path") != a.model:
            sys.exit(f"--init-adapter was trained on {acfg.get('base_model_name_or_path')}, not {a.model}")
        a.init_adapter_config = {k: acfg.get(k) for k in ("r", "lora_alpha", "lora_dropout", "modules_to_save")}
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
        log(f"init adapter {a.init_adapter}: {a.init_adapter_config} (the --lora-* flags are ignored)")
    elif not enc:
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.SEQ_CLS, r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            modules_to_save=["score"]))
    # encoder: every weight is trained (full fine-tune); checkpointing only on request
    if (a.grad_ckpt or not enc) and not a.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in params)
    total = sum(p.numel() for p in model.parameters())
    log(f"trainable {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")
    w = w.to(dev)
    thead = None
    if a.line_loss > 0:  # token head for the auxiliary line loss (fp32; trained with the model)
        thead = torch.nn.Linear(hidden_size, 1).to(dev)
        params += list(thead.parameters())
        log(f"line loss x{a.line_loss}: token head {hidden_size} -> 1")

    def to_batch(seqs):
        if enc:
            seqs = [pre + s + post for s in seqs]
        n, ml = len(seqs), max(len(s) for s in seqs)
        x = torch.full((n, ml), tok.pad_token_id, dtype=torch.long)
        m = torch.zeros((n, ml), dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s)
            m[i, :len(s)] = 1
        return x.to(dev), m.to(dev)

    def forward(x, m, hidden=False):
        # Right padding + causal attention: a real token only attends to earlier tokens, never to the
        # padding after it, and Qwen3ForSequenceClassification pools the last non-pad token by
        # input_ids, not by the mask. So dropping the mask leaves every used logit unchanged
        # (mask_free_check() below verifies this at startup). An encoder always gets the mask.
        if not a.pad_mask and not enc:
            m = None

        def run():
            if not hidden:
                return model(input_ids=x, attention_mask=m).logits.float()
            out = model(input_ids=x, attention_mask=m, output_hidden_states=True)
            return out.logits.float(), out.hidden_states[-1]
        if amp:
            with torch.autocast("cuda", dtype=amp):
                return run()
        return run()

    @torch.no_grad()
    def mask_free_check():
        """Logits without the padding mask must equal the masked ones on a ragged batch."""
        from torch.nn.attention import SDPBackend, sdpa_kernel
        model.eval()
        ids = ids_of(va[:2])
        seqs = [ids[0][:min(len(ids[0]), 96)], ids[1][:min(len(ids[1]), 40)]]
        x, m = to_batch(seqs)
        free = forward(x, m)  # forward() drops the mask
        with sdpa_kernel([SDPBackend.MATH]):  # the reference: masked, math kernel allowed
            if amp:
                with torch.autocast("cuda", dtype=amp):
                    ref = model(input_ids=x, attention_mask=m).logits.float()
            else:
                ref = model(input_ids=x, attention_mask=m).logits.float()
        d = (free - ref).abs().max().item()
        tol = 5e-2 if amp else 1e-4
        log(f"mask-free check: lengths {[len(s) for s in seqs]}, max |logit diff| {d:.2e} (tol {tol:.0e})")
        if not d <= tol:
            sys.exit("mask-free forward differs from the masked one: rerun with --pad-mask")
        model.train()

    if not a.pad_mask and not enc:
        mask_free_check()

    @torch.no_grad()
    def score(rows, what="", L=None):
        """P(vulnerable) max-pooled over windows, and the bug type at the max window."""
        model.eval()
        L = L or LW
        wins = []  # (row idx, ids)
        for i0 in range(0, len(rows), 4000):
            ch = rows[i0:i0 + 4000]
            for j, ids in enumerate(tok([x["func"] for x in ch], add_special_tokens=False)["input_ids"]):
                wins += [(i0 + j, wi) for wi in eval_windows(ids, L, a.stride)]
        wins.sort(key=lambda t: len(t[1]))
        pv = np.full(len(rows), -1.0)
        ty = np.zeros(len(rows), dtype=int)
        tot_tok, done_tok, t0 = sum(len(t[1]) for t in wins), 0, time.time()
        i, last = 0, time.time()
        while i < len(wins):
            j = i + 1  # windows are sorted by length: the last one in a batch is the longest
            while j < len(wins) and (len(wins[j][1]) + len(pre) + len(post)) * (j + 1 - i) <= a.eval_tokens_per_batch:
                j += 1
            x, m = to_batch([t[1] for t in wins[i:j]])
            pr = torch.softmax(forward(x, m), -1).cpu().numpy()
            for (ri, _), p in zip(wins[i:j], pr):
                v = 1.0 - p[SAFE]
                if v > pv[ri]:
                    pv[ri] = v
                    bug = p.copy(); bug[SAFE] = -1
                    ty[ri] = int(bug.argmax())
            done_tok += sum(len(t[1]) for t in wins[i:j])
            i = j
            if time.time() - last > 60:
                el = time.time() - t0
                log(f"  scoring {what}: {done_tok / tot_tok:.0%} ({done_tok / el:,.0f} tok/s, "
                    f"ETA {hms(el * (tot_tok - done_tok) / max(1, done_tok))})")
                last = time.time()
        model.train()
        return pv, [CLASSES[t] for t in ty]

    def select_metrics(rows, s):
        y = np.array([x["target"] for x in rows])
        auc = M._safe_auc(y, s)
        pairs = M.pairs_of(rows)
        pa = M.pair_scores(s, pairs)["pair_acc"] if pairs else 0.5
        groups = M.len_groups(rows, pairs) if pairs else ([], [])
        # length-balanced pair accuracy; raw pair accuracy if a length group is empty (smoke)
        pb = M.pair_len_balanced(s, pairs, groups)[0] if len(groups[0]) and len(groups[1]) else pa
        out = {"auc": auc, "pair_acc": pa, "pair_bal": pb}
        if a.select == "pair":  # pair accuracy; auc only breaks ties (1e-3 < one pair's 1/269)
            return {**out, "select": pa + 1e-3 * (auc or 0.5)}
        if a.select == "balanced":  # one buggy-longer pair moves it by ~1/72 > 1e-3
            return {**out, "select": pb + 1e-3 * (auc or 0.5)}
        return {**out, "select": 0.5 * ((auc or 0.5) + pa)}

    # ------------------------------------------------------------- train
    plan0 = group_steps(pack(epoch_units(a.epoch_offset), a.tokens_per_batch, random.Random(a.seed + a.epoch_offset)), a.tokens_per_step)
    steps_per_epoch = min(len(plan0), a.max_steps or len(plan0))
    ep_steps = [steps_per_epoch] * a.epochs
    plan1 = None
    if a.short_first and a.epochs > 1:  # epoch 1 is the short curriculum: count later epochs apart
        plan1 = group_steps(pack(epoch_units(1 + a.epoch_offset), a.tokens_per_batch, random.Random(a.seed + 1 + a.epoch_offset)),
                            a.tokens_per_step)
        ep_steps = [steps_per_epoch] + [min(len(plan1), a.max_steps or len(plan1))] * (a.epochs - 1)
        log(f"short-first: {ep_steps[0]} steps in epoch 1, {ep_steps[1]} in each later epoch")
    total_steps = sum(ep_steps)
    warm = max(1, int(a.warmup * total_steps))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)

    def lr_at(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total_steps - warm))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)
    ep_tokens = sum(len(x[0]) for st in plan0 for b in st for u in b for x in u)
    log(f"{steps_per_epoch} optimizer steps/epoch x {a.epochs} epochs; ~{ep_tokens / 1e6:.2f}M tokens/epoch")
    fp = hashlib.sha256(repr([(len(x[0]), sum(x[0])) for st in plan0 for b in st for u in b for x in u]).encode())
    log(f"first epoch sample: drawn as epoch {a.epoch_offset + 1}, fingerprint {fp.hexdigest()[:12]}")
    pw = None
    if a.line_loss > 0:
        tl_all = [t for st in plan0 for b in st for u in b for it in u if len(it) > 2 for t in it[2]]
        pos = sum(tl_all)
        pw = torch.tensor(min(50.0, (len(tl_all) - pos) / max(1, pos)), device=dev)
        log(f"line loss: pos_weight {pw.item():.1f}")

    hist, best = [], {"select": -1.0, "epoch": 0, "state": None}
    t_start = time.time()
    step = 0
    for ep in range(a.epochs):
        plan = plan0 if ep == 0 else plan1 if (ep == 1 and plan1 is not None) else group_steps(
            pack(epoch_units(ep + a.epoch_offset), a.tokens_per_batch, random.Random(a.seed + ep + a.epoch_offset)), a.tokens_per_step)
        plan = plan[:ep_steps[ep]]
        model.train()
        t_ep, seen_tok, ce_sum, pl_sum, last = time.time(), 0, 0.0, 0.0, time.time()
        ll_sum = 0.0
        for si, st in enumerate(plan):
            n_seq = sum(len(u) for b in st for u in b)
            n_pair = sum(1 for b in st for u in b if len(u) == 2)
            n_tl = sum(len(it[2]) for b in st for u in b for it in u if len(it) > 2)
            opt.zero_grad(set_to_none=True)
            for b in st:
                seqs, labs, pidx, tls = [], [], [], []
                for u in b:
                    if len(u) == 2:
                        pidx.append((len(seqs), len(seqs) + 1))
                    for it in u:
                        seqs.append(it[0]); labs.append(it[1])
                        tls.append(it[2] if len(it) > 2 else None)
                x, m = to_batch(seqs)
                if thead is not None:
                    lg, hid = forward(x, m, hidden=True)
                else:
                    lg = forward(x, m)
                lab = torch.tensor(labs, device=dev)
                ce = (F.cross_entropy(lg, lab, reduction="none") * w[lab]).sum() / n_seq
                loss = ce
                pl = torch.zeros((), device=dev)
                if pidx and a.pair_loss > 0:
                    s = torch.logsumexp(torch.cat([lg[:, :SAFE], lg[:, SAFE + 1:]], 1), 1) - lg[:, SAFE]
                    iv = torch.tensor([p[0] for p in pidx], device=dev)
                    ip = torch.tensor([p[1] for p in pidx], device=dev)
                    pl = F.softplus(-(s[iv] - s[ip])).sum() / max(1, n_pair)
                    loss = loss + a.pair_loss * pl
                ll = torch.zeros((), device=dev)
                if thead is not None and n_tl and any(t for t in tls):
                    off = len(pre)
                    tgt = torch.zeros(x.shape, device=dev)
                    msk = torch.zeros(x.shape, dtype=torch.bool, device=dev)
                    for i, t in enumerate(tls):
                        if t:
                            tgt[i, off:off + len(t)] = torch.tensor(t, dtype=torch.float, device=dev)
                            msk[i, off:off + len(t)] = True
                    tlog = thead(hid[msk].float()).squeeze(-1)
                    ll = F.binary_cross_entropy_with_logits(tlog, tgt[msk], pos_weight=pw,
                                                            reduction="sum") / n_tl
                    loss = loss + a.line_loss * ll
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                ce_sum += ce.item(); pl_sum += pl.item()  # each is already a per-step mean share
                ll_sum += ll.item()
                seen_tok += int(m.sum())
            if scaler.is_enabled():
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            if scaler.is_enabled():
                scaler.step(opt); scaler.update()
            else:
                opt.step()
            sched.step(); step += 1
            if time.time() - last > 120 or si == len(plan) - 1:
                el = time.time() - t_ep
                mem = f", peak {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GiB" if amp else ""
                log(f"ep {ep + 1} step {si + 1}/{len(plan)} ce={ce_sum / (si + 1):.4f} "
                    f"pair={pl_sum / (si + 1):.4f} "
                    + (f"line={ll_sum / (si + 1):.4f} " if thead is not None else "")
                    + f"lr={sched.get_last_lr()[0]:.2e} "
                    f"{seen_tok / el:,.0f} tok/s{mem}, epoch ETA {hms(el * (len(plan) - si - 1) / (si + 1))}")
                last = time.time()
        sv, _ = score(val_sel, "valid subset")
        sm = select_metrics(val_sel, sv)
        h = {"epoch": ep + 1, "ce": round(ce_sum / len(plan), 4), "pair": round(pl_sum / len(plan), 4),
             "val_auc": round(sm["auc"] or 0, 4), "val_pair_acc": round(sm["pair_acc"], 4),
             "val_pair_bal": round(sm["pair_bal"], 4), "minutes": round((time.time() - t_ep) / 60, 1)}
        if thead is not None:
            h["line"] = round(ll_sum / len(plan), 4)
        hist.append(h)
        log(f"epoch {ep + 1}/{a.epochs}: {h}")
        if sm["select"] > best["select"]:
            best = {"select": sm["select"], "epoch": ep + 1,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                              if enc or any(t in k for t in ("lora_", "modules_to_save"))},
                    "thead": ({k: v.detach().cpu().clone() for k, v in thead.state_dict().items()}
                              if thead is not None else None)}
    train_min = (time.time() - t_start) / 60
    if best["state"] is not None and best["epoch"] != a.epochs:
        model.load_state_dict(best["state"], strict=False)
        if thead is not None:
            thead.load_state_dict(best["thead"])
        log(f"restored best epoch {best['epoch']} (select={best['select']:.4f})")

    # ------------------------------------------------------------- final eval
    t_ev = time.time()
    sva, _ = score(va, "valid")
    ste, tyte = score(te, "test")
    res = M.evaluate(tag, va, sva, te, ste, type_pred=tyte, boot=not a.no_boot)
    if ju_va:
        sj, _ = score(ju_va[:2000], "juliet valid")
        res["juliet_valid_auc"] = M._safe_auc(np.array([x["target"] for x in ju_va[:2000]]), sj)
    res["run"] = {"config": vars(a), "device": dev, "trainable_params": trainable, "total_params": total,
                  "window_code_tokens": LW,
                  "history": hist, "best_epoch": best["epoch"], "train_minutes": round(train_min, 1),
                  "eval_minutes": round((time.time() - t_ev) / 60, 1), "optimizer_steps": step,
                  "comparable_to_baselines": not (a.smoke or a.eval_limit or a.max_steps)}
    with open(os.path.join(od, "metrics.json"), "w") as f:
        json.dump({tag: res}, f, indent=1, default=str)
    np.save(os.path.join(od, f"{tag}_valid.npy"), sva.astype(np.float32))
    np.save(os.path.join(od, f"{tag}_test.npy"), ste.astype(np.float32))
    with open(os.path.join(od, f"{tag}_test_types.json"), "w") as f:
        json.dump(tyte, f)
    if not a.no_save_adapter:  # decoder: the LoRA adapter + score head; encoder: the whole model
        sd = os.path.join(od, "model" if enc else "adapter")
        model.save_pretrained(sd)
        tok.save_pretrained(sd)
        if thead is not None:  # token head for line hints: logit per token of the last hidden state
            torch.save({"state": thead.state_dict(), "hidden_size": hidden_size, "offset": len(pre)},
                       os.path.join(sd, "token_head.pt"))
    ci = res.get("ci95", {})
    log(f"TEST {tag}: auc={res['auc']:.4f} {ci.get('auc', '')} ap={res['ap']:.4f} "
        f"pair_bal={res.get('pair_acc_len_balanced') or 0:.4f} {res.get('pair_acc_len_balanced_ci95', '')} "
        f"pair_acc={res['pair_acc']:.4f} {ci.get('pair_acc', '')} f1={res['at_threshold']['f1']:.4f} "
        f"recall@5%={res['recall_at_budget']['5%']:.4f} type_macro_f1={res.get('type_macro_f1', 0):.3f}")
    log("bar (reports/baselines.md): length-balanced pair_acc CI > 0.5; beat TF-IDF auc 0.838 / ap 0.131 / recall@5% 0.374")
    log(f"wrote {od}")


if __name__ == "__main__":
    main()
