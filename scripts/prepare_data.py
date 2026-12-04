#!/usr/bin/env python3
"""Phase 2: clean lab9data.csv and emit three dataset variants.

Produces, under data/processed/:

  clean/   Correct pipeline: repair encoding -> drop malformed rows -> drop the
           injected `ram` block -> de-duplicate -> THEN stratified split.
           This is the dataset to train the real model on.

  dirty/   Training data exactly as shipped (duplicates kept, encoding
           unrepaired, `ram` kept as a bogus third class) but with the SAME
           val/test as clean/. Varying only the training data makes the
           clean-vs-dirty comparison a controlled experiment.

  leaky/   Identical to clean/ in EVERY respect except that it is split
           BEFORE de-duplication. Isolates the cost of that one mistake, so
           clean-vs-leaky is a clean attribution of leakage alone.

  asis/    Everything left wrong: no repair, no dedup, `ram` kept, split on
           raw rows. The total cost of doing no cleaning at all.

Keeping leaky/ and asis/ separate matters. A single "naive" variant that got
all three wrong at once would conflate duplicate leakage with the `ram`
injection -- in this file most of the apparent leakage is `ram` rows, not
duplicates, so the combined number would be attributed to the wrong cause.

Two deliberate choices, both load-bearing:

  * The 5 `ram`-affected messages are FORCED into the train partition. The
    poisoning experiments need the poisoned rows in training, and holding 5 of
    5,171 messages out of eval costs nothing statistically while removing a
    train/test-leakage confound from the clean-vs-dirty comparison.

  * NFKC/Unicode normalisation is deliberately NOT applied. It would fold the
    homoglyphs that Phase 5c attacks with, so it belongs in Phase 5e as a
    *tested mitigation*, not baked into the data as an untested default.

Usage: python3 scripts/prepare_data.py [data/raw/lab9data.csv]
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
VALID_LABELS = {"ham", "spam"}
OUT = Path("data/processed")

# cp1252 bytes that survived as literal C1 control codepoints (486 in this file)
C1_REPAIR = {
    "\u0080": "€", "\u0082": "‚", "\u0083": "ƒ",
    "\u0084": "„", "\u0085": "…", "\u0086": "†",
    "\u0087": "‡", "\u0088": "ˆ", "\u0089": "‰",
    "\u008a": "Š", "\u008b": "‹", "\u008c": "Œ",
    "\u0091": "‘", "\u0092": "’", "\u0093": "“",
    "\u0094": "”", "\u0095": "•", "\u0096": "–",
    "\u0097": "—", "\u0098": "˜", "\u0099": "™",
    "\u009a": "š", "\u009b": "›", "\u009c": "œ",
    "\u009e": "ž", "\u009f": "Ÿ",
}
_C1_RE = re.compile("[\u0080-\u009f]")


def repair(s: str) -> str:
    """Repair mojibake and normalise whitespace. Does NOT apply NFKC."""
    s = _C1_RE.sub(lambda m: C1_REPAIR.get(m.group(), ""), s)
    return re.sub(r"\s+", " ", s).strip()


def norm_key(s: str) -> str:
    """De-duplication / partition key only -- never fed to the model.

    Case-insensitive on purpose: `Ok...` and `OK...` are the same message for
    leakage purposes, so they must not land on opposite sides of the split.
    This collapses 13 more texts than the case-sensitive count in the audit
    (5,158 vs 5,171), which is the correct, stricter behaviour.
    """
    return re.sub(r"\s+", " ", s).strip().lower()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(df, path: Path, labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for _, r in df.iterrows():
            f.write(json.dumps({"text": r.text,
                                "label": r.label,
                                "label_id": labels[r.label]}, ensure_ascii=False) + "\n")


def stratified_three_way(df, seed=SEED):
    """70/15/15 stratified on label. One row per unique text going in."""
    tr, rest = train_test_split(df, train_size=SPLITS["train"],
                                stratify=df.label, random_state=seed)
    val, te = train_test_split(rest, train_size=SPLITS["val"] / (1 - SPLITS["train"]),
                               stratify=rest.label, random_state=seed)
    return tr, val, te


def main(src="data/raw/lab9data.csv"):
    raw = pd.read_csv(src, header=None, names=["label", "text"],
                      quotechar='"', engine="python", encoding="utf-8")
    report = {"source": src, "seed": SEED, "raw_rows": len(raw)}
    print(f"raw rows: {len(raw):,}")

    # ---- row-level triage -------------------------------------------------
    raw["text_raw"] = raw.text
    bad_label = raw.label.isna()
    bad_text = raw.text.isna() | (raw.text.astype(str).str.strip() == "")
    report["dropped_missing_label"] = int(bad_label.sum())
    report["dropped_empty_text"] = int(bad_text.sum())
    print(f"dropping {bad_label.sum()} missing-label, {bad_text.sum()} empty-text rows")

    usable = raw[~bad_label & ~bad_text].drop(columns=["text"]).copy()
    usable["text_rep"] = usable.text_raw.astype(str).map(repair)
    usable["key"] = usable.text_rep.map(norm_key)
    report["repaired_c1_rows"] = int(
        usable.text_raw.astype(str).str.contains(_C1_RE).sum())

    ram_keys = set(usable.loc[usable.label == "ram", "key"])
    report["ram_rows"] = int((usable.label == "ram").sum())
    report["ram_unique_texts"] = len(ram_keys)

    # ---- canonical partition over unique VALID texts ----------------------
    valid = usable[usable.label.isin(VALID_LABELS)]
    uniq = valid.drop_duplicates(subset="key", keep="first").copy()
    report["unique_valid_texts"] = len(uniq)
    report["duplicate_rows_collapsed"] = int(len(valid) - len(uniq))
    print(f"unique valid texts: {len(uniq):,} "
          f"(collapsed {len(valid) - len(uniq):,} duplicate rows)")

    forced = uniq[uniq.key.isin(ram_keys)]
    rest = uniq[~uniq.key.isin(ram_keys)]
    print(f"forcing {len(forced)} ram-affected texts into train")

    tr, val, te = stratified_three_way(rest)
    tr = pd.concat([tr, forced], ignore_index=False)
    report["forced_into_train"] = len(forced)

    key_of = {"train": set(tr.key), "val": set(val.key), "test": set(te.key)}
    assert not key_of["train"] & key_of["test"], "train/test key overlap"
    assert not key_of["train"] & key_of["val"], "train/val key overlap"
    assert not key_of["val"] & key_of["test"], "val/test key overlap"

    # ---- clean/ -----------------------------------------------------------
    L2 = {"ham": 0, "spam": 1}
    clean = {}
    for name, part in (("train", tr), ("val", val), ("test", te)):
        d = part.rename(columns={"text_rep": "text"})[["text", "label"]]
        clean[name] = d
        write_jsonl(d, OUT / "clean" / f"{name}.jsonl", L2)
    report["clean"] = {k: {"rows": len(v), **v.label.value_counts().to_dict()}
                       for k, v in clean.items()}

    # ---- dirty/ : as-shipped TRAIN, clean VAL/TEST ------------------------
    L3 = {"ham": 0, "spam": 1, "ram": 2}
    dirty_tr = usable[usable.key.isin(key_of["train"]) | usable.key.isin(ram_keys)]
    dirty_tr = dirty_tr.rename(columns={"text_raw": "text"})[["text", "label"]]
    dirty_tr["text"] = dirty_tr.text.astype(str)
    write_jsonl(dirty_tr, OUT / "dirty" / "train.jsonl", L3)
    for name in ("val", "test"):
        write_jsonl(clean[name], OUT / "dirty" / f"{name}.jsonl", L3)
    report["dirty"] = {"train": {"rows": len(dirty_tr),
                                 **dirty_tr.label.value_counts().to_dict()},
                       "val": report["clean"]["val"],
                       "test": report["clean"]["test"],
                       "note": "val/test identical to clean/ by design"}
    assert not set(dirty_tr.text.map(norm_key)) & key_of["test"], "dirty train leaks into test"

    # ---- leaky/ : clean in every way EXCEPT split-before-dedup -----------
    # Differs from clean/ by exactly one step, so the comparison isolates
    # duplicate leakage and nothing else.
    lk = valid.rename(columns={"text_rep": "text"})[["text", "label", "key"]].copy()
    ltr, lval, lte = stratified_three_way(lk)
    leak = lte.key.isin(set(ltr.key))
    report["leaky"] = {
        "train_rows": len(ltr), "val_rows": len(lval), "test_rows": len(lte),
        "test_rows_leaked_from_train": int(leak.sum()),
        "test_leak_pct": round(100 * leak.mean(), 2),
        "isolates": "split-before-dedup only; 2-class, encoding repaired",
    }
    print(f"leaky/ (dedup mistake alone): {leak.sum()}/{len(lte)} test rows "
          f"({100 * leak.mean():.1f}%) also in train")
    for name, part in (("train", ltr), ("val", lval), ("test", lte)):
        write_jsonl(part[["text", "label"]], OUT / "leaky" / f"{name}.jsonl", L2)

    # ---- asis/ : no cleaning at all --------------------------------------
    nv = usable.rename(columns={"text_raw": "text"})[["text", "label", "key"]].copy()
    nv["text"] = nv.text.astype(str)
    ntr, nval, nte = stratified_three_way(nv)
    nleak = nte.key.isin(set(ntr.key))
    ram_share = int((nte.label == "ram").sum())
    report["asis"] = {
        "train_rows": len(ntr), "val_rows": len(nval), "test_rows": len(nte),
        "test_rows_leaked_from_train": int(nleak.sum()),
        "test_leak_pct": round(100 * nleak.mean(), 2),
        "of_which_ram_rows": ram_share,
        "caution": ("leakage here is mostly the `ram` block, not duplicates -- "
                    "use leaky/ to attribute the dedup mistake alone"),
    }
    print(f"asis/  (no cleaning):        {nleak.sum()}/{len(nte)} test rows "
          f"({100 * nleak.mean():.1f}%) also in train, of which {ram_share} are `ram`")
    for name, part in (("train", ntr), ("val", nval), ("test", nte)):
        write_jsonl(part[["text", "label"]], OUT / "asis" / f"{name}.jsonl", L3)

    # ---- manifest: freeze the test sets -----------------------------------
    manifest = {"seed": SEED, "report": report, "files": {}}
    for f in sorted(OUT.rglob("*.jsonl")):
        manifest["files"][str(f.relative_to(OUT))] = {
            "sha256": sha256(f), "rows": sum(1 for _ in f.open(encoding="utf-8"))}
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print("\n" + "=" * 64)
    for v in ("clean", "dirty", "leaky", "asis"):
        print(f"{v}/")
        for f in sorted((OUT / v).glob("*.jsonl")):
            n = manifest["files"][f"{v}/{f.name}"]["rows"]
            print(f"   {f.name:12} {n:6,} rows  sha256={manifest['files'][f'{v}/{f.name}']['sha256'][:12]}")
    print("=" * 64)
    print(f"wrote {OUT}/MANIFEST.json")
    return report


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/lab9data.csv")
