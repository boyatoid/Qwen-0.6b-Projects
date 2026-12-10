#!/usr/bin/env python3
"""Backup trainer for TPUs (PyTorch/XLA): train_qwen.py's recipe in fixed shapes.

Part of the TPU backup path (tpu/README.md); scripts/train_qwen.py and the GPU notebooks are
untouched. What is shared and what differs:

  * The same data: the sampling block of train_qwen.main() (every pool, negative sampler,
    curriculum, renaming, line labels, eval subsets) is copied verbatim between the markers
    "# ---- data" and "# ---- model" below, and tpu/check_fork.py fails if it drifts from the
    copy in scripts/train_qwen.py. Helpers (windows, metrics, logging) are imported, not copied.
  * The same model setup (LoRA r/alpha/targets and score head for the decoder; full fine-tune
    for the encoder), losses (class-weighted CE + pair loss + optional line loss), optimizer
    (AdamW, warmup + cosine), clipping, best-epoch rule, final evaluation and outputs.
  * Fixed shapes for XLA: training units are grouped by length bucket into micro-batches of a
    fixed number of rows (tokens_per_batch // bucket, at least 2 so a pair fits); unused rows
    are filler with zero loss weight. Pair indices and the line-loss mask are dense, fixed-size
    tensors. So the batches are not the same as on the GPU (different grouping of units), and a
    TPU run is a different draw of the same recipe, not a bit-for-bit copy.
  * No host syncs inside the step loop: losses accumulate on the device and are read at log time.
  * bf16 autocast on the TPU (--dtype bf16; the T4 used fp16 autocast); --dtype fp32 for checks.
  * The padding mask is always passed (the GPU decoder drops it; train_qwen.py checks that this
    is exact for right padding, so both are the same model function).
  * --seeds S1 S2 ...: one independent run per TPU core (torch_xla.launch), each writing
    <out>/<tag>-s<seed>/. No gradient sharing between cores.

  # CPU check with XLA emulated on the CPU:
  PJRT_DEVICE=CPU python3 tasks/memsafe/tpu/train_xla.py --encoder --smoke --dtype fp32
  # Kaggle TPU VM: the enc-bal-ctrl recipe on 4 seeds at once
  python3 tasks/memsafe/tpu/train_xla.py --encoder --train primevul --epochs 3 --select balanced \
      --seeds 42 43 44 45 --tag enc-bal-ctrl-tpu --out /kaggle/working/outputs
"""
import argparse
import collections
import copy
import json
import math
import os
import random
import sys
import time

import numpy as np

# transformers swaps in "hub kernels" by default, and its kernel library rejects XLA devices
os.environ.setdefault("USE_HUB_KERNELS", "NO")
# every Python scalar goes to the device as data: by default XLA bakes "special" values (0, 1)
# into the program as constants, so a step whose lr or divisor is 0 or 1 compiles a new one
os.environ.setdefault("XLA_NO_SPECIAL_SCALARS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.normpath(os.path.join(HERE, "..", "scripts"))
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, HERE)
import c_rename  # noqa: E402,F401  (used by the copied data block)
import metrics as M  # noqa: E402
from classes import CLASSES  # noqa: E402
from train_encoder import ENCODER_DEFAULTS  # noqa: E402
from train_qwen import (DATA, changed_mask, diff_window, eval_windows, hms, load,  # noqa: E402,F401
                        log)
from xla_common import bucket_of, compile_count, fixed_batch, make_buckets, plan_eval, rows_for  # noqa: E402

CI = {c: i for i, c in enumerate(CLASSES)}
SAFE = CI["safe"]


def parse(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--encoder" in argv:  # train_encoder.py's defaults; later flags still win
        argv.remove("--encoder")
        argv = ENCODER_DEFAULTS + argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # ---- the options of train_qwen.py (same names and defaults) ----
    ap.add_argument("--arch", default="decoder", choices=["decoder", "encoder"])
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--train", default="primevul",
                    choices=["primevul", "primevul+juliet", "juliet", "primevul+megavul",
                             "primevul+megavul1", "mutations"])
    ap.add_argument("--short-first", type=int, default=0)
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--verified-pairs", nargs="+", default=None)
    ap.add_argument("--verified-keep", default="yes,too_long")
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
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--val-neg", type=int, default=3000)
    ap.add_argument("--select", default="mean", choices=["mean", "pair", "balanced"])
    ap.add_argument("--neg-sampling", default="random", choices=["random", "matched", "mixed"])
    ap.add_argument("--rename-ids", type=float, default=0.0)
    ap.add_argument("--line-loss", type=float, default=0.0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--eval-limit", type=int, default=None)
    ap.add_argument("--no-boot", action="store_true")
    ap.add_argument("--no-save-adapter", action="store_true")
    ap.add_argument("--init-adapter", default=None, metavar="DIR")
    ap.add_argument("--smoke-save", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--smoke", action="store_true")
    # ---- TPU only ----
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16", help="autocast type on the device")
    ap.add_argument("--buckets", type=int, nargs="+", default=[256, 512, 1024],
                    help="padded lengths; --max-len is always added")
    ap.add_argument("--log-steps", type=int, default=0,
                    help="also log every N optimizer steps (with the XLA compile count; probes)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="one run per TPU core, one seed each (tag gets -s<seed>)")
    a = ap.parse_args(argv)
    a.pad_mask = True  # always on here (see the docstring)
    return a


def train(a, index=0):
    import torch
    import torch.nn.functional as F
    import torch_xla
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
    dev = torch_xla.device()
    amp = torch.bfloat16 if a.dtype == "bf16" else None
    log(f"[{tag}] device {dev} (process {index}), autocast {amp}")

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

    # ---------------------------------------------------------------- model
    # Qwen3 under XLA bf16 autocast: SDPA got fp32 query/key (after q_norm/k_norm) and a bf16
    # value and refused; the eager attention's matmuls are autocast ops, so it runs. The encoder
    # keeps SDPA (checked in bf16 on emulated XLA).
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=len(CLASSES), dtype=torch.float32,
        attn_implementation="sdpa" if enc else "eager")
    model.config.pad_token_id = tok.pad_token_id
    hidden_size = model.config.hidden_size
    model.config.use_cache = False
    model.config.id2label = dict(enumerate(CLASSES))
    model.config.label2id = CI
    if a.init_adapter:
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
    if (a.grad_ckpt or not enc) and not a.no_grad_ckpt:
        # torch.utils.checkpoint has no XLA device module, so use torch_xla's checkpoint, which
        # supports only the reentrant form (use_reentrant=True also makes transformers mark the
        # input embeddings as requiring grad, so the LoRA weights inside checkpointed layers train)
        import functools
        import torch_xla.utils.checkpoint as xcp
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        fn = functools.partial(xcp.checkpoint, use_reentrant=True)
        n_ck = 0
        for mod in model.modules():
            if getattr(mod, "gradient_checkpointing", False):
                mod._gradient_checkpointing_func = fn
                n_ck += 1
        log(f"gradient checkpointing: torch_xla checkpoint on {n_ck} modules")
    model.to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in params)
    total = sum(p.numel() for p in model.parameters())
    log(f"trainable {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")
    w = w.to(dev)
    thead = None
    if a.line_loss > 0:
        thead = torch.nn.Linear(hidden_size, 1).to(dev)
        params += list(thead.parameters())
        log(f"line loss x{a.line_loss}: token head {hidden_size} -> 1")

    buckets = make_buckets(a.buckets, a.max_len)
    extra = len(pre) + len(post)
    log(f"buckets {buckets}; train rows per batch "
        + ", ".join(f"{L}:{rows_for(L, a.tokens_per_batch, 2)}" for L in buckets)
        + "; eval rows " + ", ".join(f"{L}:{rows_for(L, a.eval_tokens_per_batch)}" for L in buckets))

    def forward(x, m, hidden=False):
        def run():
            if not hidden:
                return model(input_ids=x, attention_mask=m).logits.float()
            out = model(input_ids=x, attention_mask=m, output_hidden_states=True)
            return out.logits.float(), out.hidden_states[-1]
        if amp:
            with torch.autocast("xla", dtype=amp):
                return run()
        return run()

    def pack_fixed(units, rng):
        """Micro-batches of whole units, all of one length bucket, at most rows_for(L) rows."""
        rng.shuffle(units)
        by = collections.defaultdict(list)
        for u in units:
            by[bucket_of(max(len(x[0]) for x in u) + extra, buckets)].append(u)
        batches = []
        for L in buckets:
            R = rows_for(L, a.tokens_per_batch, 2)
            cur, n = [], 0
            for u in by[L]:
                if cur and n + len(u) > R:
                    batches.append((L, cur))
                    cur, n = [], 0
                cur.append(u)
                n += len(u)
            if cur:
                batches.append((L, cur))
        rng.shuffle(batches)
        return batches

    def group_fixed(batches):
        """Optimizer steps of >= tokens_per_step real tokens (train_qwen.group_steps)."""
        steps, cur, t = [], [], 0
        for b in batches:
            cur.append(b)
            t += sum(len(x[0]) for u in b[1] for x in u)
            if t >= a.tokens_per_step:
                steps.append(cur)
                cur, t = [], 0
        if cur:
            steps.append(cur)
        return steps

    def plan_epoch(ep):
        return group_fixed(pack_fixed(epoch_units(ep), random.Random(a.seed + ep)))

    @torch.no_grad()
    def score(rows, what=""):
        """P(vulnerable) max-pooled over windows, and the bug type at the max window."""
        model.eval()
        wins = []
        for i0 in range(0, len(rows), 4000):
            ch = rows[i0:i0 + 4000]
            for j, ids in enumerate(tok([x["func"] for x in ch], add_special_tokens=False)["input_ids"]):
                wins += [(i0 + j, wi) for wi in eval_windows(ids, LW, a.stride)]
        batches = plan_eval(wins, buckets, extra, a.eval_tokens_per_batch)
        pv = np.full(len(rows), -1.0)
        ty = np.zeros(len(rows), dtype=int)
        pending = []

        def flush():
            for ws, p in pending:
                for (ri, _), q in zip(ws, p.cpu().numpy()):
                    v = 1.0 - q[SAFE]
                    if v > pv[ri]:
                        pv[ri] = v
                        bug = q.copy(); bug[SAFE] = -1
                        ty[ri] = int(bug.argmax())
            pending.clear()
        tot, done, t0, last = sum(len(t[1]) for t in wins) or 1, 0, time.time(), time.time()
        for L, ws in batches:
            x, m = fixed_batch(torch, [t[1] for t in ws], L, rows_for(L, a.eval_tokens_per_batch),
                               tok.pad_token_id, pre, post)
            pending.append((ws, torch.softmax(forward(x.to(dev), m.to(dev)), -1)))
            torch_xla.sync()
            done += sum(len(t[1]) for t in ws)
            if len(pending) >= 32:
                flush()
            if time.time() - last > 60:
                el = time.time() - t0
                log(f"  scoring {what}: {done / tot:.0%} ({done / el:,.0f} tok/s, "
                    f"ETA {hms(el * (tot - done) / max(1, done))})")
                last = time.time()
        flush()
        model.train()
        return pv, [CLASSES[t] for t in ty]

    def select_metrics(rows, s):
        y = np.array([x["target"] for x in rows])
        auc = M._safe_auc(y, s)
        pairs = M.pairs_of(rows)
        pa = M.pair_scores(s, pairs)["pair_acc"] if pairs else 0.5
        groups = M.len_groups(rows, pairs) if pairs else ([], [])
        pb = M.pair_len_balanced(s, pairs, groups)[0] if len(groups[0]) and len(groups[1]) else pa
        out = {"auc": auc, "pair_acc": pa, "pair_bal": pb}
        if a.select == "pair":
            return {**out, "select": pa + 1e-3 * (auc or 0.5)}
        if a.select == "balanced":
            return {**out, "select": pb + 1e-3 * (auc or 0.5)}
        return {**out, "select": 0.5 * ((auc or 0.5) + pa)}

    # ---------------------------------------------------------------- train
    plan0 = plan_epoch(0)
    steps_per_epoch = min(len(plan0), a.max_steps or len(plan0))
    ep_steps = [steps_per_epoch] * a.epochs
    plan1 = None
    if a.short_first and a.epochs > 1:
        plan1 = plan_epoch(1)
        ep_steps = [steps_per_epoch] + [min(len(plan1), a.max_steps or len(plan1))] * (a.epochs - 1)
        log(f"short-first: {ep_steps[0]} steps in epoch 1, {ep_steps[1]} in each later epoch")
    total_steps = sum(ep_steps)
    warm = max(1, int(a.warmup * total_steps))
    # capturable: the step count and bias corrections stay on the device (a host-side step count
    # would change the compiled program every step). The lr is a device tensor too: as a Python
    # float, 1 - lr * wd rounds to exactly 1.0 late in the cosine schedule, and that alone
    # compiled a new optimizer program (checked on emulated XLA; final weights are identical).
    opt = torch.optim.AdamW(params, lr=torch.tensor(a.lr, device=dev), weight_decay=a.wd, capturable=True)

    def lr_at(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total_steps - warm))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    ep_tokens = sum(len(x[0]) for st in plan0 for b in st for u in b[1] for x in u)
    log(f"{steps_per_epoch} optimizer steps/epoch x {a.epochs} epochs; ~{ep_tokens / 1e6:.2f}M tokens/epoch")
    pw = None
    if a.line_loss > 0:
        tl_all = [t for st in plan0 for b in st for u in b[1] for it in u if len(it) > 2 for t in it[2]]
        pos = sum(tl_all)
        pw = torch.tensor(min(50.0, (len(tl_all) - pos) / max(1, pos)), device=dev)
        log(f"line loss: pos_weight {min(50.0, (len(tl_all) - pos) / max(1, pos)):.1f}")

    hist, best = [], {"select": -1.0, "epoch": 0, "state": None}
    t_start = time.time()
    step = 0
    for ep in range(a.epochs):
        plan = plan0 if ep == 0 else plan1 if (ep == 1 and plan1 is not None) else plan_epoch(ep)
        plan = plan[:ep_steps[ep]]
        model.train()
        t_ep, seen_tok, last = time.time(), 0, time.time()
        ce_acc = torch.zeros((), device=dev)
        pl_acc = torch.zeros((), device=dev)
        ll_acc = torch.zeros((), device=dev)
        for si, st in enumerate(plan):
            n_seq = sum(len(u) for _, b in st for u in b)
            n_pair = sum(1 for _, b in st for u in b if len(u) == 2)
            n_tl = sum(len(it[2]) for _, b in st for u in b for it in u if len(it) > 2)
            # per-step divisors as device tensors, not constants in the program
            inv_seq = torch.tensor(1.0 / n_seq, device=dev)
            inv_pair = torch.tensor(1.0 / max(1, n_pair), device=dev)
            inv_tl = torch.tensor(1.0 / max(1, n_tl), device=dev)
            for L, b in st:
                R = rows_for(L, a.tokens_per_batch, 2)
                seqs, labs, pidx, tls = [], [], [], []
                for u in b:
                    if len(u) == 2:
                        pidx.append((len(seqs), len(seqs) + 1))
                    for it in u:
                        seqs.append(it[0]); labs.append(it[1])
                        tls.append(it[2] if len(it) > 2 else None)
                x, m = fixed_batch(torch, seqs, L, R, tok.pad_token_id, pre, post)
                rw = torch.zeros(R); rw[:len(seqs)] = 1.0                 # filler rows: weight 0
                lab = torch.zeros(R, dtype=torch.long); lab[:len(labs)] = torch.tensor(labs)
                P = R // 2
                iv = torch.zeros(P, dtype=torch.long); ip = torch.zeros(P, dtype=torch.long)
                pm = torch.zeros(P)
                for k, (i, j) in enumerate(pidx):
                    iv[k], ip[k], pm[k] = i, j, 1.0
                x, m, rw, lab, iv, ip, pm = (t.to(dev) for t in (x, m, rw, lab, iv, ip, pm))
                if thead is not None:
                    lg, hid = forward(x, m, hidden=True)
                else:
                    lg = forward(x, m)
                ce = (F.cross_entropy(lg, lab, reduction="none") * w[lab] * rw).sum() * inv_seq
                loss = ce
                pl = torch.zeros((), device=dev)
                if a.pair_loss > 0:
                    s = torch.logsumexp(torch.cat([lg[:, :SAFE], lg[:, SAFE + 1:]], 1), 1) - lg[:, SAFE]
                    pl = (F.softplus(-(s[iv] - s[ip])) * pm).sum() * inv_pair
                    loss = loss + a.pair_loss * pl
                ll = torch.zeros((), device=dev)
                if thead is not None:
                    off = len(pre)
                    tgt = torch.zeros((R, L)); msk = torch.zeros((R, L))
                    for i, t in enumerate(tls):
                        if t:
                            tgt[i, off:off + len(t)] = torch.tensor(t, dtype=torch.float)
                            msk[i, off:off + len(t)] = 1.0
                    tgt, msk = tgt.to(dev), msk.to(dev)
                    tlog = thead(hid.float()).squeeze(-1)
                    ll = (F.binary_cross_entropy_with_logits(tlog, tgt, pos_weight=pw, reduction="none")
                          * msk).sum() * inv_tl
                    loss = loss + a.line_loss * ll
                loss.backward()
                ce_acc += ce.detach(); pl_acc += pl.detach(); ll_acc += ll.detach()
                seen_tok += sum(len(q) for q in seqs) + extra * len(seqs)
                torch_xla.sync()
                if os.environ.get("TPU_DEBUG_COMPILES"):
                    log(f"  micro-batch L={L} rows={len(seqs)}/{R} pairs={len(pidx)}: compiles {compile_count()}")
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            # zero the gradients inside the optimizer program, so every micro-batch of the next
            # step compiles to the same program (zeroing at the start of a step would make the
            # first micro-batch of each step a program of its own)
            opt.zero_grad(set_to_none=False)
            sched.step(); step += 1
            torch_xla.sync()
            if os.environ.get("TPU_DEBUG_COMPILES"):
                log(f"  optimizer step {step}: compiles {compile_count()}")
            if time.time() - last > 120 or si == len(plan) - 1 or (a.log_steps and (si + 1) % a.log_steps == 0):
                el = time.time() - t_ep
                log(f"[{tag}] ep {ep + 1} step {si + 1}/{len(plan)} ce={ce_acc.item() / (si + 1):.4f} "
                    f"pair={pl_acc.item() / (si + 1):.4f} "
                    + (f"line={ll_acc.item() / (si + 1):.4f} " if thead is not None else "")
                    + f"lr={float(sched.get_last_lr()[0]):.2e} {seen_tok / el:,.0f} tok/s, "
                    f"XLA compiles {compile_count()}, epoch ETA {hms(el * (len(plan) - si - 1) / (si + 1))}")
                last = time.time()
        ce_m, pl_m, ll_m = ce_acc.item() / len(plan), pl_acc.item() / len(plan), ll_acc.item() / len(plan)
        sv, _ = score(val_sel, "valid subset")
        sm = select_metrics(val_sel, sv)
        h = {"epoch": ep + 1, "ce": round(ce_m, 4), "pair": round(pl_m, 4),
             "val_auc": round(sm["auc"] or 0, 4), "val_pair_acc": round(sm["pair_acc"], 4),
             "val_pair_bal": round(sm["pair_bal"], 4), "minutes": round((time.time() - t_ep) / 60, 1),
             "xla_compiles": compile_count()}
        if thead is not None:
            h["line"] = round(ll_m, 4)
        hist.append(h)
        log(f"[{tag}] epoch {ep + 1}/{a.epochs}: {h}")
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

    # ---------------------------------------------------------------- final eval
    t_ev = time.time()
    sva, _ = score(va, "valid")
    ste, tyte = score(te, "test")
    res = M.evaluate(tag, va, sva, te, ste, type_pred=tyte, boot=not a.no_boot)
    if ju_va:
        sj, _ = score(ju_va[:2000], "juliet valid")
        res["juliet_valid_auc"] = M._safe_auc(np.array([x["target"] for x in ju_va[:2000]]), sj)
    res["run"] = {"config": vars(a), "device": f"xla:{dev}", "trainable_params": trainable,
                  "total_params": total, "window_code_tokens": LW,
                  "history": hist, "best_epoch": best["epoch"], "train_minutes": round(train_min, 1),
                  "eval_minutes": round((time.time() - t_ev) / 60, 1), "optimizer_steps": step,
                  "xla_compiles": compile_count(),
                  "comparable_to_baselines": not (a.smoke or a.eval_limit or a.max_steps)}
    with open(os.path.join(od, "metrics.json"), "w") as f:
        json.dump({tag: res}, f, indent=1, default=str)
    np.save(os.path.join(od, f"{tag}_valid.npy"), sva.astype(np.float32))
    np.save(os.path.join(od, f"{tag}_test.npy"), ste.astype(np.float32))
    with open(os.path.join(od, f"{tag}_test_types.json"), "w") as f:
        json.dump(tyte, f)
    if not a.no_save_adapter:
        model.to("cpu")
        sd = os.path.join(od, "model" if enc else "adapter")
        model.save_pretrained(sd)
        tok.save_pretrained(sd)
        if thead is not None:
            torch.save({"state": thead.cpu().state_dict(), "hidden_size": hidden_size, "offset": len(pre)},
                       os.path.join(sd, "token_head.pt"))
    ci = res.get("ci95", {})
    log(f"TEST {tag}: auc={res['auc']:.4f} {ci.get('auc', '')} ap={res['ap']:.4f} "
        f"pair_bal={res.get('pair_acc_len_balanced') or 0:.4f} {res.get('pair_acc_len_balanced_ci95', '')} "
        f"pair_acc={res['pair_acc']:.4f} {ci.get('pair_acc', '')} f1={res['at_threshold']['f1']:.4f} "
        f"recall@5%={res['recall_at_budget']['5%']:.4f} type_macro_f1={res.get('type_macro_f1', 0):.3f}")
    log(f"wrote {od}")


def per_core(index, a):
    """torch_xla.launch target: core `index` trains seed a.seeds[index]; spare cores idle."""
    import torch_xla
    torch_xla.device()  # every process joins the runtime, even an idle one
    if index >= len(a.seeds):
        return
    b = copy.deepcopy(a)
    b.seed = a.seeds[index]
    b.tag = f"{a.tag or 'run'}-s{b.seed}"
    b.seeds = None
    train(b, index)


def main():
    a = parse()
    if a.seeds and len(a.seeds) > 1:
        import torch_xla
        torch_xla.launch(per_core, args=(a,))
    else:
        if a.seeds:
            a.seed, a.tag, a.seeds = a.seeds[0], f"{a.tag or 'run'}-s{a.seeds[0]}", None
        train(a)


if __name__ == "__main__":
    main()
