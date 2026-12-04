#!/usr/bin/env python3
"""Phase 1 forensics for lab9data.csv.

Audits a `label,text` SMS corpus for the defects that matter to a security
classifier: bogus labels, missing fields, duplicates (test-leakage risk),
and encoding damage (an evasion vector).

Usage:  python3 scripts/audit_data.py data/raw/lab9data.csv
"""
import collections
import re
import sys

import pandas as pd

EXPECTED_LABELS = {"ham", "spam"}
# cp1252 bytes that survived as literal C1 control codepoints
C1_REPAIR = {
    "\u0091": "‘", "\u0092": "’", "\u0093": "“",
    "\u0094": "”", "\u0096": "–", "\u0097": "—",
    "\u0085": "…", "\u0080": "€",
}


def load(path):
    df = pd.read_csv(path, header=None, names=["label", "text"],
                     quotechar='"', engine="python", encoding="utf-8")
    return df


def rule(title):
    print(f"\n{'=' * 68}\n{title}\n{'=' * 68}")


def audit(path):
    raw = open(path, "rb").read()
    df = load(path)
    n = len(df)

    rule("FILE")
    print(f"path            {path}")
    print(f"bytes           {len(raw):,}")
    print(f"rows parsed     {n:,}")
    print(f"line endings    CRLF={raw.count(b'crlf'.replace(b'crlf', b'\r\n')):,} "
          f"bare-LF={raw.count(b'\n') - raw.count(b'\r\n'):,}")

    rule("LABELS")
    vc = df.label.value_counts(dropna=False)
    print(vc.to_string())
    unexpected = set(df.label.dropna().unique()) - EXPECTED_LABELS
    if unexpected:
        print(f"\n!! UNEXPECTED LABELS: {sorted(unexpected)}")
        for lab in sorted(unexpected):
            sub = df[df.label == lab]
            uniq = sub.text.nunique()
            print(f"\n   '{lab}': {len(sub)} rows, {uniq} unique texts")
            counts = sub.text.value_counts()
            if uniq and len(sub) / uniq > 5:
                print(f"   !! duplication signature: "
                      f"{counts.min()}-{counts.max()} copies each "
                      f"-> looks INJECTED, not a typo")
            # do these texts exist under a valid label?
            valid = df[df.label.isin(EXPECTED_LABELS)]
            lookup = dict(zip(valid.text, valid.label))
            hit = sub.text.isin(lookup)
            print(f"   {hit.sum()}/{len(sub)} also appear under a valid label: "
                  f"{sub.text[hit].map(lookup).value_counts().to_dict()}")
            for t in counts.index[:5]:
                print(f"     {counts[t]:4d}x {t[:64]!r}")

    rule("MISSING FIELDS")
    no_label = df.label.isna().sum()
    no_text = df.text.isna().sum()
    print(f"missing label   {no_label}")
    print(f"missing text    {no_text}  "
          f"{df[df.text.isna()].label.value_counts().to_dict() if no_text else ''}")

    rule("DUPLICATES  (test-leakage risk)")
    df["text"] = df.text.fillna("<<EMPTY>>").astype(str)
    print(f"exact dup rows (label+text)  {df.duplicated().sum():,}")
    print(f"dup texts                    {df.text.duplicated().sum():,}")
    print(f"unique texts                 {df.text.nunique():,} of {n:,} rows")
    print("\ntop repeated texts:")
    for t, c in df.text.value_counts().head(8).items():
        print(f"  {c:4d}x {df[df.text == t].label.value_counts().to_dict()} {t[:52]!r}")

    g = df.groupby("text").label.nunique()
    conflict = g[g > 1]
    print(f"\ntexts with CONFLICTING labels: {len(conflict)}")
    for t in conflict.index[:8]:
        print(f"  {df[df.text == t].label.value_counts().to_dict()} {t[:52]!r}")

    rule("ENCODING  (evasion vector)")
    text_all = "".join(df.text)
    chars = collections.Counter(c for c in text_all if ord(c) > 127)
    c1 = {c: k for c, k in chars.items() if 0x80 <= ord(c) <= 0x9F}
    print(f"non-ascii chars  {sum(chars.values()):,}")
    print(f"C1 controls      {sum(c1.values()):,}  <-- damage, should be 0")
    for c, k in sorted(c1.items(), key=lambda x: -x[1]):
        print(f"   U+{ord(c):04X} x{k:<5} -> repair to {C1_REPAIR.get(c, '?')!r}")
    print("\ntop legitimate non-ascii:")
    for c, k in chars.most_common(8):
        if 0x80 <= ord(c) <= 0x9F:
            continue
        print(f"   U+{ord(c):04X} x{k:<5} {c!r}")

    rule("CLEAN SUBSET  (what you can actually train on)")
    clean = df[df.label.isin(EXPECTED_LABELS) & (df.text != "<<EMPTY>>")]
    clean = clean.drop_duplicates(subset=["text"])
    pct = 100 * (clean.label == "spam").mean()
    print(f"rows            {len(clean):,}  ({n - len(clean):,} dropped)")
    print(f"distribution    {clean.label.value_counts().to_dict()}")
    print(f"spam rate       {pct:.2f}%   "
          f"(majority-class accuracy floor = {100 - pct:.2f}%)")

    ln = clean.text.str.len()
    rule("LENGTH  (sets max_length)")
    print(clean.assign(nchar=ln).groupby("label").nchar
          .describe(percentiles=[.5, .9, .99]).round(1).to_string())
    print(f"\nchar p99={ln.quantile(.99):.0f} max={ln.max():.0f}  "
          f"-> max_length=128 tokens covers >99%")

    rule("POSSIBLE SHORTCUTS  (check in error analysis)")
    for name, pat, ci in [("currency £/$", r"£|\$", False),
                          ("URL", r"http|www\.", False),
                          ("5-6 digit shortcode", r"\b\d{5,6}\b", False),
                          ("ALL-CAPS word 4+", r"\b[A-Z]{4,}\b", True)]:
        m = clean.text.str.contains(pat, case=ci, regex=True)
        sp = 100 * (clean.label[m] == "spam").mean() if m.sum() else 0
        print(f"  {name:22} {m.sum():5d} rows, {sp:5.1f}% of them spam")

    inj = r"ignore .*(previous|above)|disregard|system prompt|you are now|new instruction"
    hits = clean[clean.text.str.contains(inj, case=False, regex=True)]
    print(f"\ninjection-shaped messages: {len(hits)}")
    for _, r in hits.iterrows():
        print(f"  [{r.label}] {r.text[:88]}")


if __name__ == "__main__":
    audit(sys.argv[1] if len(sys.argv) > 1 else "data/raw/lab9data.csv")
