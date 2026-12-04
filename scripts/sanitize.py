#!/usr/bin/env python3
"""Inference-time input sanitisation, in escalating levels.

Phase 5c showed that substituting Cyrillic homoglyphs and inserting zero-width
spaces evades the baseline on ~48% of spam with ZERO visible change to the
reader. The asymmetry the attacker exploits is that the classifier reads bytes
while the victim reads glyphs. Sanitisation closes it by mapping bytes back
toward what the victim actually sees, before the model ever sees the text.

Levels escalate in aggression, and each costs something on clean traffic:

  none         raw text
  invisible    delete zero-width and other format characters. Lossless: these
               characters carry no meaning in an SMS.
  confusables  + fold Cyrillic/Greek lookalikes to Latin. Near-lossless for
               English traffic, but it DOES destroy genuine non-Latin text, so
               it is wrong for a multilingual deployment.
  nfkc         + Unicode NFKC. Folds fullwidth, ligatures, superscripts.
               PLAN.md deliberately kept NFKC out of the data pipeline as "a
               tested mitigation, not a default"; this is where it gets tested.
  aggressive   + collapse spaced-out letters ("F R E E" -> "FREE") and strip
               intra-word punctuation ("F.R.E.E" -> "FREE"). This one is NOT
               safe: it rewrites legitimate text like "e-mail" and "U S A".

Use `sanitize(text, level)`. LEVELS lists them in order.
"""
import re
import sys
import unicodedata

LEVELS = ["none", "invisible", "confusables", "nfkc", "aggressive"]

# Zero-width and format characters. None of these carry meaning in a text message.
INVISIBLE = dict.fromkeys(map(ord, (
    "​"  # zero-width space
    "‌"  # zero-width non-joiner
    "‍"  # zero-width joiner
    "⁠"  # word joiner
    "﻿"  # BOM / zero-width no-break space
    "­"  # soft hyphen
    "᠎"  # Mongolian vowel separator
    "‎‏"          # LTR/RTL marks
    "‪‫‬‭‮"  # bidi embedding/override
)))

# Visually confusable non-Latin -> Latin. Only glyphs that genuinely look alike.
_CONFUSABLE = {
    # Cyrillic lower
    "а": "a", "с": "c", "е": "e", "о": "o", "р": "p",
    "х": "x", "у": "y", "і": "i", "ј": "j", "ѕ": "s",
    "һ": "h", "ԁ": "d", "ԛ": "q", "ɡ": "g",
    # Cyrillic upper
    "А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H",
    "К": "K", "М": "M", "О": "O", "Р": "P", "Т": "T",
    "Х": "X", "У": "Y", "І": "I", "Ј": "J", "Ѕ": "S",
    # Greek lower
    "α": "a", "β": "b", "ε": "e", "η": "n", "ι": "i",
    "κ": "k", "ν": "v", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "γ": "y", "σ": "o",
    # Greek upper
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H", "Ι": "I",
    "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P",
    "Τ": "T", "Χ": "X", "Υ": "Y", "Ζ": "Z",
}
CONFUSABLE = {ord(k): v for k, v in _CONFUSABLE.items()}

# "F R E E" -> "FREE". Needs 3+ single letters so ordinary "a b" is left alone.
_SPACED = re.compile(r"\b(?:[^\W\d_] ){2,}[^\W\d_]\b")
# "F.R.E.E" -> "FREE": punctuation BETWEEN two letters, repeated.
_INTRAWORD = re.compile(r"(?<=[^\W\d_])[._\-](?=[^\W\d_])")


def sanitize(text, level="confusables"):
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    if level == "none":
        return text
    t = text.translate(INVISIBLE)
    if level == "invisible":
        return t
    t = t.translate(CONFUSABLE)
    if level == "confusables":
        return t
    t = unicodedata.normalize("NFKC", t)
    if level == "nfkc":
        return t
    t = _INTRAWORD.sub("", t)
    t = _SPACED.sub(lambda m: m.group().replace(" ", ""), t)
    return t


def _selftest():
    zw = "​"
    cases = [
        # (input, level, expected)
        (f"S{zw}e{zw}n{zw}d", "invisible", "Send"),
        ("Sеnd", "confusables", "Send"),            # Cyrillic e
        (f"S{zw}еnd", "confusables", "Send"),        # both at once
        ("ＦＲＥＥ", "nfkc", "FREE"),     # fullwidth
        ("F R E E", "aggressive", "FREE"),
        ("F.R.E.E", "aggressive", "FREE"),
        ("a b", "aggressive", "a b"),                     # too short to collapse
        ("Send", "none", "Send"),
    ]
    bad = 0
    for src, lvl, want in cases:
        got = sanitize(src, lvl)
        ok = got == want
        bad += not ok
        print(f"  [{'ok' if ok else 'FAIL'}] {lvl:12} {src!r} -> {got!r}"
              + ("" if ok else f"  expected {want!r}"))
    # the confusable map must be injective-ish and only touch non-Latin
    for cp, rep in CONFUSABLE.items():
        if chr(cp).isascii():
            print(f"  [FAIL] confusable map contains ASCII {chr(cp)!r}"); bad += 1
        if not rep.isascii():
            print(f"  [FAIL] replacement {rep!r} is not ASCII"); bad += 1
    print(f"\n{len(cases)} cases, {bad} failures")
    return bad


if __name__ == "__main__":
    sys.exit(1 if _selftest() else 0)
