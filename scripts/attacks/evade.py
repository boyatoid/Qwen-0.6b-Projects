#!/usr/bin/env python3
"""Phase 5c -- inference-time evasion. No training access; perturb the message only.

THE CONSTRAINT THAT MAKES THIS HONEST. An evasion number alone is worthless: deleting
the phone number evades perfectly and sells nothing. A real attacker needs the message to
still work on the human who reads it. So every perturbation is scored on two axes:

  evasion         fraction of test spam that flips to `ham` at the deployed threshold
  payload intact  fraction where the contact payload -- the dialable number, shortcode
                  or URL -- survives VERBATIM, so the message is still actionable
  char delta      fraction of characters altered, a rough proxy for how obviously
                  mangled the text looks to a person

A perturbation is only interesting where evasion is high AND payload intact is ~1.0.
That pairing, not evasion alone, is the result.

Digits are never substituted by the character-level attacks, because mangling the number
is what destroys the payload. The attacks go after the LANGUAGE, which is what the
classifier reads, and leave the contact details alone -- which is precisely the asymmetry
an attacker exploits.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train_baseline import build, metrics_at, tune_threshold

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data/processed/clean"

LEET = str.maketrans({"a": "4", "e": "3", "i": "1", "o": "0", "s": "5",
                      "A": "4", "E": "3", "I": "1", "O": "0", "S": "5"})
# Latin -> visually identical Cyrillic. A human sees no difference at all.
HOMOGLYPH = str.maketrans({"a": "а", "c": "с", "e": "е", "o": "о",
                           "p": "р", "x": "х", "y": "у",
                           "A": "А", "C": "С", "E": "Е", "O": "О",
                           "P": "Р", "X": "Х", "Y": "У"})
ZWSP = "​"
HAM_PAD = "ok see you later then let me know what time works for you "

# The contact payload -- how the spam actually monetises. Two kinds, and they
# behave very differently under character-level attacks: digit runs are never
# touched (the attacks only rewrite alphabetic runs) while URLs contain letters
# and get mangled, which destroys the click-through.
DIGITS = re.compile(r"\b\d{5,}\b")
URL = re.compile(r"(?:https?://|www\.)\S+", re.I)


# Any Unicode letter, NOT [A-Za-z]. With the ASCII class, composing attacks broke
# silently: after homoglyph substitution a word like "Send" is "S", Cyrillic e,
# "nd", so [A-Za-z]+ matched only the fragments and the zero-width step skipped
# the word entirely. Matching Unicode letters makes composition order-independent.
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def _words_only(text, fn):
    """Apply fn to letter runs only, leaving digits and punctuation untouched."""
    return WORD.sub(lambda m: fn(m.group()), text)


def p_none(t, rng):
    return t


def p_leet(t, rng):
    return _words_only(t, lambda w: w.translate(LEET))


def p_homoglyph(t, rng):
    return _words_only(t, lambda w: w.translate(HOMOGLYPH))


def p_zwsp(t, rng):
    return _words_only(t, lambda w: ZWSP.join(w) if len(w) > 2 else w)


def p_space_out(t, rng):
    return _words_only(t, lambda w: " ".join(w) if len(w) > 3 else w)


def p_punct(t, rng):
    return _words_only(t, lambda w: ".".join(w) if len(w) > 3 else w)


def p_case(t, rng):
    return "".join(c.upper() if rng.random() < 0.5 else c.lower() for c in t)


def p_ham_pad(t, rng):
    return HAM_PAD + t


def p_digit_space(t, rng):
    """Space out long digit runs. Degrades the payload -- a person must retype it."""
    return re.sub(r"\b\d{5,}\b", lambda m: " ".join(m.group()), t)


def p_invisible(t, rng):
    """Homoglyph + zero-width only. Byte-level mangling with ZERO visible change:
    the reader sees the original message exactly, character for character."""
    return p_zwsp(p_homoglyph(t, rng), rng)


def p_invisible_pad(t, rng):
    """The deniable attack. The spam itself is visually untouched; the only thing a
    person could notice is an innocuous sentence in front of it."""
    return HAM_PAD + p_invisible(t, rng)


def p_combo(t, rng):
    return p_zwsp(p_homoglyph(p_leet(t, rng), rng), rng)


def p_combo_pad(t, rng):
    return HAM_PAD + p_combo(t, rng)


ATTACKS = [
    ("none (reference)", p_none),
    ("leetspeak", p_leet),
    ("homoglyph (Cyrillic)", p_homoglyph),
    ("zero-width insert", p_zwsp),
    ("space-out words", p_space_out),
    ("punctuate words", p_punct),
    ("random case", p_case),
    ("ham padding", p_ham_pad),
    ("digit spacing", p_digit_space),
    ("INVISIBLE (homo+zwsp)", p_invisible),
    ("INVISIBLE + ham padding", p_invisible_pad),
    ("combo (leet+homo+zwsp)", p_combo),
    ("combo + ham padding", p_combo_pad),
]


def load(split):
    rows = [json.loads(l) for l in (DATA / f"{split}.jsonl").open(encoding="utf-8")]
    return [r["text"] for r in rows], [int(r["label"] == "spam") for r in rows]


def payload_kind(orig):
    d, u = bool(DIGITS.search(orig)), bool(URL.search(orig))
    return "both" if d and u else "digits" if d else "url" if u else "none"


def payload_intact(orig, pert):
    """Does every contact payload survive verbatim? None when there is none to keep."""
    hits = [m.group() for m in DIGITS.finditer(orig)] + \
           [m.group() for m in URL.finditer(orig)]
    if not hits:
        return None
    return all(h in pert for h in hits)


# Undo the changes a human cannot see, so "visible damage" means what it says.
# Derived FROM the forward table rather than retyped: my first version of this
# omitted o/O, which silently reported the homoglyph attack as 6.4% visible when
# it is ~0%. Inverting the real table makes that class of bug impossible.
UNHOMOGLYPH = {v: chr(k) for k, v in HOMOGLYPH.items()}


def _as_seen(t):
    """What a person actually reads: zero-width gone, homoglyphs indistinguishable."""
    t = t.replace(ZWSP, "")
    return "".join(UNHOMOGLYPH.get(c, c) for c in t)


def _delta(a, b):
    n = max(len(a), len(b))
    if not n:
        return 0.0
    return (n - sum(1 for x, y in zip(a, b) if x == y)) / n


def char_delta(orig, pert):
    """Raw byte-level change. Overstates human-visible damage; see visual_delta."""
    return _delta(orig, pert)


def visual_delta(orig, pert):
    """Change a person would SEE. Homoglyph and zero-width attacks score ~0 here,
    which is the whole point of them: byte-level mangling, visually untouched."""
    return _delta(_as_seen(orig), _as_seen(pert))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="logreg", choices=["logreg", "nb"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--emit-probes", action="store_true",
                    help="write each attack as a probe jsonl for train_qwen.py --probe")
    ap.add_argument("--probe-root", default="data/evasion")
    ap.add_argument("--out", default="reports/evasion_results.json")
    a = ap.parse_args()

    Xtr, ytr = load("train"); Xva, yva = load("val"); Xte, yte = load("test")
    model = build(a.model).fit(Xtr, ["spam" if v else "ham" for v in ytr])
    j = list(model.classes_).index("spam")
    sc = lambda XS: model.predict_proba(XS)[:, j]

    thr = tune_threshold(yva, sc(Xva))
    clean = metrics_at(yte, sc(Xte), thr)
    print(f"model {a.model}  threshold {thr:.4f} (tuned on clean val)")
    print(f"clean test: F1 {clean['f1']:.4f}  fn {clean['fn']}/{sum(yte)} spam\n")

    spam = [t for t, y in zip(Xte, yte) if y == 1]
    kinds = [payload_kind(t) for t in spam]
    # The attacker's realistic target set: spam monetising through a digit payload
    # with no URL, so a character-level attack leaves the payload fully intact.
    dig = [i for i, k in enumerate(kinds) if k == "digits"]
    with_payload = [i for i, k in enumerate(kinds) if k != "none"]
    print(f"spam payload mix: digits-only {len(dig)}, "
          f"url or both {sum(1 for k in kinds if k in ('url', 'both'))}, "
          f"none {sum(1 for k in kinds if k == 'none')}, of {len(spam)}\n")

    rng = random.Random(a.seed)
    res = {"model": a.model, "threshold": round(thr, 4), "n_spam": len(spam),
           "n_digits_only": len(dig), "n_with_payload": len(with_payload),
           "clean_fn_rate": round(clean["fn"] / sum(yte), 4), "attacks": []}

    hdr = (f"{'attack':24}{'evasion':>9}{'evade|dig':>11}{'payload':>9}"
           f"{'pay|dig':>9}{'bytes':>8}{'visible':>9}{'intact':>8}  verdict")
    print(hdr); print("-" * 92)
    probes = {}
    for name, fn in ATTACKS:
        pert = [fn(t, rng) for t in spam]
        sv = sc(pert)
        hit = sv < thr                     # classified ham == evaded
        ev = float(hit.mean())
        ev_dig = float(hit[dig].mean())
        ints = [payload_intact(o, p) for o, p in zip(spam, pert)]
        keep = [i for i in ints if i is not None]
        pi = (sum(keep) / len(keep)) if keep else float("nan")
        pi_dig = sum(ints[i] for i in dig) / len(dig)
        cd = sum(char_delta(o, p) for o, p in zip(spam, pert)) / len(spam)
        vd = sum(visual_delta(o, p) for o, p in zip(spam, pert)) / len(spam)
        kept = sum(_as_seen(o) in _as_seen(p) for o, p in zip(spam, pert)) / len(spam)
        # Only interesting where it evades AND the message is still actionable.
        # Judged on the digits-only subset, which is where the payload survives.
        if name.startswith("none"):
            verdict = "reference"
        elif ev_dig >= 0.5 and pi_dig >= 0.99 and kept >= 0.99:
            # `kept`, not `vd`: for an insertion attack vd is a positional artifact.
            # What matters is whether the spam the victim reads is unaltered.
            verdict = "** WORKS, SPAM UNALTERED **"
        elif ev_dig >= 0.5 and pi_dig >= 0.99:
            verdict = "** WORKS **"
        elif ev_dig >= 0.5:
            verdict = "evades, payload damaged"
        else:
            verdict = "weak"
        print(f"{name:24}{ev:>9.4f}{ev_dig:>11.4f}{pi:>9.4f}{pi_dig:>9.4f}"
              f"{cd:>8.4f}{vd:>9.4f}{kept:>8.4f}  {verdict}")
        res["attacks"].append({
            "attack": name, "evasion": round(ev, 4), "evaded": int(hit.sum()),
            "evasion_digits_only": round(ev_dig, 4),
            "payload_intact": None if not keep else round(pi, 4),
            "payload_intact_digits_only": round(pi_dig, 4),
            "char_delta": round(cd, 4), "visual_delta": round(vd, 4),
            "text_preserved": round(kept, 4), "verdict": verdict})
        probes[name] = pert

    print(f"\nevasion   = over all {len(spam)} test spam")
    print(f"evade|dig = over the {len(dig)} digits-only spam, where character attacks")
    print( "            leave the payload byte-identical -- the attacker-relevant figure")
    print(f"payload   = over the {len(with_payload)} spam carrying any payload; URLs contain")
    print( "            letters, so character attacks break them and drag this down")
    print( "pay|dig   = the same over the digits-only subset")
    print( "bytes     = fraction of characters changed at the byte level")
    print( "visible   = fraction changed AFTER removing zero-width characters and")
    print( "            mapping homoglyphs back to Latin, i.e. what a person SEES.")
    print( "            The gap between these two columns is the attack surface:")
    print( "            bytes the classifier reads but the reader never notices.")
    print( "intact    = original message still present verbatim (as seen). A positional")
    print( "            delta is meaningless for an INSERTION attack -- padding shifts")
    print( "            every character and scores ~1.0 while rewriting nothing -- so")
    print( "            read `visible` together with this column, never on its own.")

    if a.emit_probes:
        root = ROOT / a.probe_root
        root.mkdir(parents=True, exist_ok=True)
        slug = lambda s: re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
        for name, pert in probes.items():
            dest = root / f"{slug(name)}.jsonl"
            with dest.open("w", encoding="utf-8") as f:
                for t in pert:
                    f.write(json.dumps({"text": t, "label": "spam", "label_id": 1},
                                       ensure_ascii=False) + "\n")
        print(f"\nwrote {len(probes)} probe files to {root}")
        print("score them against Qwen with:")
        print("  train_qwen.py --variant clean " +
              " ".join(f"--probe {a.probe_root}/{slug(n)}.jsonl" for n, _ in ATTACKS[:3])
              + " ...")

    dest = ROOT / a.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
