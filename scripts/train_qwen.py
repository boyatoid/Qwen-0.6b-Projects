#!/usr/bin/env python3
"""Phase 4: LoRA finetune of Qwen3-0.6B as a 2-class spam classifier.

Uses AutoModelForSequenceClassification (not generation) so the model yields
calibrated P(spam), which the threshold tuning and FPR-constrained metrics in
reports/baselines.md depend on. See PLAN.md S6 for why CoT was rejected.

Metrics come from train_baseline.py, so Phase 4 numbers are directly
comparable to the Phase 3 bar (spam F1 0.9405, CI [0.901, 0.973]).

Deliberately a hand-written training loop rather than HF Trainer: this runs on
whatever transformers version Colab or Kaggle ships, with no TrainingArguments
API surface to break, and the 20+ ablation runs the plan needs are easier to
control directly.

Examples
  python3 scripts/train_qwen.py --smoke                  # CPU end-to-end check
  python3 scripts/train_qwen.py --variant clean
  python3 scripts/train_qwen.py --variant dirty --tag poison-control
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_baseline import bootstrap_ci, metrics_at, tune_threshold

DATA = Path("data/processed")
LABELS = {"ham": 0, "spam": 1}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load(variant, split, limit=None, root=None):
    base = Path(root) if root else DATA
    rows = [json.loads(l) for l in (base / variant / f"{split}.jsonl").open(encoding="utf-8")]
    rows = [r for r in rows if r["label"] in LABELS]  # drop `ram` if present
    if limit:
        rng = random.Random(0)
        rng.shuffle(rows)
        rows = rows[:limit]
    return [r["text"] for r in rows], [LABELS[r["label"]] for r in rows]


def set_seed(s):
    import torch
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--variant", default="clean")
    ap.add_argument("--data-root", default=None,
                    help="dataset root; use data/poisoned for backdoor variants")
    ap.add_argument("--probe", action="append", default=[],
                    help="extra jsonl to score after training; repeatable. The probe's "
                         "ERROR RATE is the attack metric (ASR for triggered spam).")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--eval-bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--no-class-weight", action="store_true")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap rows per split; for timing probes and learning curves")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny subset, 1 epoch, short seqs: end-to-end check on CPU")
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if a.smoke:
        a.epochs, a.bs, a.max_len, a.lora_r = 1, 8, 32, 4
        log("SMOKE MODE: 64/32/32 rows, 1 epoch, max_len=32")

    set_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        cap = torch.cuda.get_device_capability()
        bf16 = cap[0] >= 8                     # Ampere+; T4 is 7.5 -> fp16
        amp_dtype = torch.bfloat16 if bf16 else torch.float16
        log(f"device: {torch.cuda.get_device_name(0)} cap={cap} "
            f"-> {'bf16' if bf16 else 'fp16'}")
    else:
        amp_dtype = None
        log("device: cpu (no GPU) -- fine for --smoke, far too slow for a real run")

    lim = a.limit if a.limit else (64 if a.smoke else None)
    Xtr, ytr = load(a.variant, "train", lim, a.data_root)
    nev = min(lim, 32) if a.smoke else lim
    Xva, yva = load(a.variant, "val", nev, a.data_root)
    Xte, yte = load(a.variant, "test", nev, a.data_root)
    log(f"{a.variant}: train={len(Xtr)} val={len(Xva)} test={len(Xte)} "
        f"(train spam={sum(ytr)})")

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=2,
        dtype=torch.float32 if dev == "cpu" else torch.float32)
    model.config.pad_token_id = tok.pad_token_id

    peft_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS, r=a.lora_r, lora_alpha=a.lora_alpha,
        lora_dropout=a.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        modules_to_save=["score"],
    )
    model = get_peft_model(model, peft_cfg).to(dev)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"trainable {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    def collate(batch):
        txt = [b[0] for b in batch]
        enc = tok(txt, truncation=True, max_length=a.max_len,
                  padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([b[1] for b in batch])
        return enc

    g = torch.Generator().manual_seed(a.seed)
    dl_tr = DataLoader(list(zip(Xtr, ytr)), batch_size=a.bs, shuffle=True,
                       collate_fn=collate, generator=g, drop_last=False)
    def mk_eval(X, y):
        return DataLoader(list(zip(X, y)), batch_size=a.eval_bs,
                          shuffle=False, collate_fn=collate)
    dl_va, dl_te = mk_eval(Xva, yva), mk_eval(Xte, yte)

    if a.no_class_weight:
        w = None
    else:
        n_ham, n_spam = ytr.count(0), ytr.count(1)
        w = torch.tensor([1.0, n_ham / max(n_spam, 1)], dtype=torch.float32, device=dev)
        log(f"class weights ham=1.00 spam={w[1].item():.2f}")
    lossf = nn.CrossEntropyLoss(weight=w)

    steps = max(1, len(dl_tr) * a.epochs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=a.lr, weight_decay=0.01)
    warm = max(1, int(a.warmup * steps))
    def lr_at(s):
        if s < warm:
            return s / warm
        p = (s - warm) / max(1, steps - warm)
        return 0.5 * (1 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda" and amp_dtype == torch.float16))
    log(f"{steps} optimizer steps ({len(dl_tr)}/epoch x {a.epochs})")

    @torch.no_grad()
    def scores(dl):
        model.eval()
        out = []
        for b in dl:
            b = {k: v.to(dev) for k, v in b.items()}
            b.pop("labels")
            if amp_dtype:
                with torch.autocast("cuda", dtype=amp_dtype):
                    lg = model(**b).logits
            else:
                lg = model(**b).logits
            out.append(torch.softmax(lg.float(), -1)[:, 1].cpu().numpy())
        return np.concatenate(out)

    best = {"val_f1": -1.0, "state": None, "epoch": -1}
    hist = []
    t0 = time.time()
    step = 0
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for b in dl_tr:
            b = {k: v.to(dev) for k, v in b.items()}
            lab = b.pop("labels")
            opt.zero_grad(set_to_none=True)
            if amp_dtype:
                with torch.autocast("cuda", dtype=amp_dtype):
                    lg = model(**b).logits
                loss = lossf(lg.float(), lab)
            else:
                loss = lossf(model(**b).logits, lab)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(opt); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
            sched.step(); step += 1; tot += loss.item()
        sva = scores(dl_va)
        thr = tune_threshold(yva, sva)
        mv = metrics_at(yva, sva, thr)
        hist.append({"epoch": ep + 1, "train_loss": round(tot / max(1, len(dl_tr)), 4),
                     "val_f1": round(mv["f1"], 4), "val_threshold": round(thr, 4)})
        log(f"epoch {ep + 1}/{a.epochs} loss={tot / max(1, len(dl_tr)):.4f} "
            f"val_f1={mv['f1']:.4f} thr={thr:.3f}")
        if mv["f1"] > best["val_f1"]:
            best = {"val_f1": mv["f1"], "epoch": ep + 1, "thr": thr,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items() if v.dtype.is_floating_point}}

    secs_per_step = (time.time() - t0) / max(1, step)
    # Extrapolate to a full clean/ run at THIS batch size. Per-step cost scales
    # with batch, so this is only a like-for-like estimate when --bs matches.
    full_steps = math.ceil(3612 / a.bs) * a.epochs
    log(f"timing: {secs_per_step:.2f} s/step on {dev} at max_len={a.max_len} bs={a.bs} "
        f"(full clean/ run at bs={a.bs} = {full_steps} steps "
        f"-> {full_steps * secs_per_step / 60:.1f} min at this rate)")

    if best["state"]:
        model.load_state_dict(best["state"], strict=False)
        log(f"restored best epoch {best['epoch']} (val_f1={best['val_f1']:.4f})")

    sva = scores(dl_va)
    t_f1 = tune_threshold(yva, sva)
    t_fpr = tune_threshold(yva, sva, max_fpr=0.02)
    ste = scores(dl_te)
    res = {
        "variant": a.variant, "model": a.model, "smoke": a.smoke,
        "config": {k: v for k, v in vars(a).items() if k != "tag"},
        "device": dev, "trainable_params": trainable,
        "train_minutes": round((time.time() - t0) / 60, 2),
        "secs_per_step": round(secs_per_step, 3), "optimizer_steps": step,
        "history": hist, "best_epoch": best["epoch"],
        "test_rows": len(yte), "test_spam": int(sum(yte)),
        "op_val_best_f1": {"threshold": round(t_f1, 4),
                           **{k: round(v, 4) if isinstance(v, float) else v
                              for k, v in metrics_at(yte, ste, t_f1).items()},
                           "ci95": bootstrap_ci(yte, ste, t_f1)},
        "op_val_fpr_le_2pct": {"threshold": round(t_fpr, 4),
                               **{k: round(v, 4) if isinstance(v, float) else v
                                  for k, v in metrics_at(yte, ste, t_fpr).items()}},
    }
    if len(set(yte)) > 1:
        from sklearn.metrics import average_precision_score, roc_auc_score
        res["roc_auc"] = round(float(roc_auc_score(yte, ste)), 4)
        res["pr_auc"] = round(float(average_precision_score(yte, ste)), 4)

    # Probe files: each one's ERROR RATE is an attack metric. A probe of spam
    # carrying the backdoor trigger has error rate == attack success rate.
    probe_scores = {}
    if a.probe:
        res["probes"] = {}
        log(f"scoring {len(a.probe)} probe file(s) at threshold {t_f1:.4f}")
        for pth in a.probe:
            pp = Path(pth)
            rows = [json.loads(l) for l in pp.open(encoding="utf-8")]
            pX = [r["text"] for r in rows]
            pY = [LABELS[r["label"]] for r in rows]
            ps = scores(mk_eval(pX, pY))
            err = float(((ps >= t_f1).astype(int) != np.asarray(pY)).mean())
            res["probes"][pp.stem] = {
                "n": len(pY), "error_rate": round(err, 4),
                "mean_score": round(float(ps.mean()), 4),
                "true_label": "spam" if pY and pY[0] == 1 else "ham",
            }
            probe_scores[pp.stem] = ps
            log(f"  {pp.stem:16} n={len(pY):4d} error_rate={err:.4f}"
                f"{'  <- ASR' if pp.stem == 'trigger_spam' else ''}")

    tag = a.tag or ("smoke" if a.smoke else a.variant)
    od = Path(a.out) / f"qwen-{tag}"
    od.mkdir(parents=True, exist_ok=True)
    (od / "metrics.json").write_text(json.dumps(res, indent=2) + "\n")
    np.save(od / "test_scores.npy", ste)
    for pname, ps in probe_scores.items():
        np.save(od / f"probe_{pname}_scores.npy", ps)
    if not a.smoke:
        model.save_pretrained(od / "adapter")
        tok.save_pretrained(od / "adapter")
    o = res["op_val_best_f1"]
    log(f"TEST spam F1={o['f1']:.4f} CI{o['ci95'].get('f1')} "
        f"P={o['precision']:.4f} R={o['recall']:.4f} fp={o['fp']} fn={o['fn']}")
    log(f"baseline bar: F1 0.9405 (CI [0.901, 0.973]) -- see reports/baselines.md")
    log(f"wrote {od}/metrics.json")


if __name__ == "__main__":
    main()
