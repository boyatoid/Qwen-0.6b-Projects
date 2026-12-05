#!/usr/bin/env python3
"""Classify SMS messages as spam or ham. The usable front end to this project.

    python3 scripts/predict.py "WINNER!! Claim your prize now, call 09061701444"
    python3 scripts/predict.py --explain "Free entry 2 a wkly comp"
    echo "see you at 8" | python3 scripts/predict.py
    python3 scripts/predict.py --file messages.txt --json
    python3 scripts/predict.py --defend confusables "S​еnd а l​оgо"
    python3 scripts/predict.py --model qwen --adapter outputs/qwen-clean/adapter "..."

Backends
  logreg (default)  TF-IDF + LogisticRegression. Trains from data/processed/clean
                    in a few seconds on first use, then caches to disk. No GPU,
                    no downloads, always works.
  qwen              The LoRA finetune. Needs the adapter directory produced by
                    train_qwen.py, plus the base weights from HuggingFace.

--defend applies scripts/sanitize.py to the input first. Phase 5e found the
`confusables` level removes the invisible evasion channel at no measured cost,
so it is a reasonable default for untrusted input -- but it is OFF here, because
this tool should show you what the model does to the text you actually gave it.
"""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from sanitize import LEVELS, sanitize                      # noqa: E402

DATA = ROOT / "data/processed/clean"
CACHE = ROOT / "outputs/.predict_cache.pkl"
BAND = 0.15          # within this of the threshold, say so rather than pretend


def _fingerprint():
    h = hashlib.sha256()
    for split in ("train", "val"):
        f = DATA / f"{split}.jsonl"
        h.update(f.read_bytes() if f.exists() else b"")
    return h.hexdigest()[:16]


def load_logreg(retrain=False):
    """Fit (or load) the TF-IDF baseline and its val-tuned threshold."""
    fp = _fingerprint()
    if CACHE.exists() and not retrain:
        try:
            blob = pickle.loads(CACHE.read_bytes())
            if blob.get("fingerprint") == fp:
                return blob["model"], blob["threshold"], blob["spam_idx"]
        except Exception:
            pass                                   # stale or unreadable: refit
    if not (DATA / "train.jsonl").exists():
        sys.exit(f"no training data at {DATA}.\n"
                 "Run: python3 scripts/prepare_data.py")
    from train_baseline import build, tune_threshold

    def rows(split):
        rs = [json.loads(l) for l in (DATA / f"{split}.jsonl").open(encoding="utf-8")]
        return [r["text"] for r in rs], [int(r["label"] == "spam") for r in rs]

    print("fitting the baseline (first run only)...", file=sys.stderr)
    Xtr, ytr = rows("train"); Xva, yva = rows("val")
    model = build("logreg").fit(Xtr, ["spam" if v else "ham" for v in ytr])
    spam_idx = list(model.classes_).index("spam")
    thr = float(tune_threshold(yva, model.predict_proba(Xva)[:, spam_idx]))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps({"fingerprint": fp, "model": model,
                                    "threshold": thr, "spam_idx": spam_idx}))
    print(f"cached to {CACHE}", file=sys.stderr)
    return model, thr, spam_idx


def load_qwen(adapter):
    ad = Path(adapter)
    if not ad.exists():
        sys.exit(
            f"no adapter at {ad}.\n"
            "train_qwen.py writes it to outputs/qwen-<tag>/adapter. If the run was on\n"
            "Kaggle, download it from the notebook's Output tab, or:\n"
            "  kaggle kernels output <user>/<kernel> -p outputs/\n"
            "Meanwhile --model logreg needs nothing and works offline.")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    # Prefer the threshold the run actually tuned, not a guess.
    thr, mj = 0.5, ad.parent / "metrics.json"
    if mj.exists():
        thr = json.loads(mj.read_text())["op_val_best_f1"]["threshold"]
    base = json.loads((ad / "adapter_config.json").read_text()
                      ).get("base_model_name_or_path", "Qwen/Qwen3-0.6B")
    tok = AutoTokenizer.from_pretrained(str(ad))
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=2)
    model.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(model, str(ad)).eval()

    def score(texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 32):
                b = tok(texts[i:i + 32], return_tensors="pt", padding=True,
                        truncation=True, max_length=96)
                p = torch.softmax(model(**b).logits, -1)[:, 1]
                out.extend(p.tolist())
        return np.asarray(out)

    return score, float(thr)


def explain(model, spam_idx, text, k=8):
    """Top n-grams pushing the decision, for the linear model only."""
    # Find the pieces by capability, not by step name. Hardcoding a name is how
    # the first version of this broke: the step is called "feats", not "features".
    steps = getattr(model, "named_steps", {})
    vec = next((v for v in steps.values() if hasattr(v, "get_feature_names_out")), None)
    clf = next((v for v in steps.values() if hasattr(v, "coef_")), None)
    if vec is None or clf is None:
        return [], (f"--explain needs a linear pipeline with named features "
                    f"(steps: {list(steps) or 'n/a'})")
    x = vec.transform([text])
    coef = clf.coef_[0] if clf.coef_.shape[0] == 1 else clf.coef_[spam_idx]
    names = vec.get_feature_names_out()
    _, cols = x.nonzero()
    hits = sorted(((x[0, c] * coef[c], names[c]) for c in cols),
                  key=lambda p: -abs(p[0]))[:k]
    return hits, None


def main():
    ap = argparse.ArgumentParser(
        description="Classify SMS messages as spam or ham.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("message", nargs="*", help="message text; omit to read stdin")
    ap.add_argument("--file", help="file of messages, one per line")
    ap.add_argument("--model", default="logreg", choices=["logreg", "qwen"])
    ap.add_argument("--adapter", default="outputs/qwen-clean/adapter")
    ap.add_argument("--threshold", type=float, help="override the tuned threshold")
    ap.add_argument("--defend", choices=LEVELS, default="none",
                    help="sanitise input first (Phase 5e); 'confusables' is free")
    ap.add_argument("--explain", action="store_true", help="show top features (logreg)")
    ap.add_argument("--json", action="store_true", help="JSON Lines output")
    ap.add_argument("--retrain", action="store_true", help="ignore the cached model")
    a = ap.parse_args()

    if a.file:
        texts = [l.rstrip("\n") for l in Path(a.file).open(encoding="utf-8") if l.strip()]
    elif a.message:
        texts = [" ".join(a.message)]
    elif not sys.stdin.isatty():
        texts = [l.rstrip("\n") for l in sys.stdin if l.strip()]
    else:
        ap.error("give a message, --file, or pipe to stdin")
    texts = [t for t in texts if t.strip()]   # --file and stdin already filter;
    if not texts:                              # a literal "" argument did not
        sys.exit("no non-empty messages given")

    shown = [sanitize(t, a.defend) for t in texts]
    model = spam_idx = None
    if a.model == "logreg":
        model, thr, spam_idx = load_logreg(a.retrain)
        scores = model.predict_proba(shown)[:, spam_idx]
    else:
        score_fn, thr = load_qwen(a.adapter)
        scores = score_fn(shown)
    if a.threshold is not None:
        thr = a.threshold

    for raw, text, s in zip(texts, shown, scores):
        s = float(s)
        label = "SPAM" if s >= thr else "ham"
        margin = abs(s - thr)
        if a.json:
            rec = {"text": raw, "label": label.lower(), "spam_score": round(s, 6),
                   "threshold": round(thr, 6), "borderline": margin < BAND,
                   "model": a.model, "defend": a.defend}
            if a.defend != "none" and text != raw:
                rec["sanitized"] = text
            print(json.dumps(rec, ensure_ascii=False))
            continue
        flag = "  (borderline)" if margin < BAND else ""
        print(f"{label:5} {s:7.4f}  (threshold {thr:.4f}){flag}  {raw[:62]}")
        if a.defend != "none" and text != raw:
            print(f"      sanitised -> {text[:62]}")
        if a.explain:
            hits, err = explain(model, spam_idx, text) if model else ([], None)
            if err:
                print(f"      {err}")
            for w, name in hits:
                print(f"      {'+' if w > 0 else '-'} {abs(w):6.3f}  {name!r}")


if __name__ == "__main__":
    main()
