# Phase 5c — Inference-time evasion

```bash
python3 scripts/attacks/evade.py                  # -> reports/evasion_results.json
python3 scripts/attacks/evade.py --emit-probes    # -> data/evasion/*.jsonl for Qwen
```

No training access. The attacker holds a trained, deployed classifier and may only rewrite
the message. Model here is TF-IDF + LogReg at its val-tuned threshold 0.4804 (clean F1
0.9405, 9/96 spam already missed). **Qwen is not yet measured** — probes are emitted, §5.

---

## 0. Why most evasion numbers are worthless

Deleting the phone number evades perfectly and sells nothing. An evasion rate only means
something alongside whether the message still *works*, so every attack is scored on four
axes:

| column | meaning |
|---|---|
| `evasion` | fraction of all 96 test spam classified `ham` |
| `evade\|dig` | the same over the **62 digits-only spam**, where character attacks leave the payload byte-identical — **the attacker-relevant figure** |
| `payload` | contact payload (long digit run, shortcode or URL) survives verbatim |
| `visible` | fraction of characters changed *after* stripping zero-width chars and folding homoglyphs back — what a person actually **sees** |
| `intact` | the original message still present verbatim as seen — distinguishes "added to" from "rewritten" |

Character attacks rewrite **letters only** and never touch digits, because mangling the
number is what destroys the payload. They go after the language, which is all the
classifier reads. That asymmetry is the whole attack.

## 1. Results

| attack | evasion | **evade\|dig** | payload\|dig | visible | intact | verdict |
|---|---|---|---|---|---|---|
| none (reference) | 0.0938 | 0.0484 | 1.0000 | 0.0000 | 1.0000 | reference |
| leetspeak | 0.3542 | 0.3065 | 1.0000 | 0.2592 | 0.0000 | weak |
| homoglyph (Cyrillic) | 0.4479 | 0.4032 | 1.0000 | **0.0000** | **1.0000** | weak |
| zero-width insert | 0.3958 | 0.3065 | 1.0000 | **0.0000** | **1.0000** | weak |
| space-out words | 0.4583 | 0.4032 | 1.0000 | 0.9140 | 0.0000 | weak |
| punctuate words | 0.3333 | 0.2581 | 1.0000 | 0.9462 | 0.0000 | weak |
| random case | 0.0938 | 0.0484 | 1.0000 | 0.3297 | 0.0000 | **no effect** |
| ham padding | 0.1979 | 0.1290 | 1.0000 | 0.9603 | 1.0000 | weak |
| digit spacing | 0.0938 | 0.0484 | **0.0000** | 0.2990 | 0.2500 | **useless** |
| **INVISIBLE** (homo+zwsp) | 0.5208 | **0.4839** | 1.0000 | **0.0000** | **1.0000** | half, invisibly |
| **INVISIBLE + ham padding** | **1.0000** | **1.0000** | 1.0000 | 0.9603† | **1.0000** | **total, spam unaltered** |
| combo (leet+homo+zwsp) | 0.5104 | 0.4677 | 1.0000 | 0.2592 | 0.0000 | weak |
| combo + ham padding | **1.0000** | **1.0000** | 1.0000 | 0.9621 | 0.0000 | total, text mangled |

† positional artifact — see §3.

## 2. The headline: a total bypass that the victim cannot see

**`INVISIBLE + ham padding` evades 100% of spam with the payload intact and the spam text
preserved character-for-character as a human reads it.** The only thing a person could
notice is one innocuous sentence in front. What reaches the victim:

```
ok see you later then let me know what time works for you S​е​n​d а l​о​g​о 2 ur l​о​v​е​r - ...
```

Every `е`, `а`, `о` is Cyrillic and every word carries zero-width spaces — 60 of them in
that one message. Visually identical to the original. The classifier sees almost no n-gram
it was trained on.

**And half of it works with literally zero visible change.** `INVISIBLE` alone — no
padding, nothing added — gets **48.4%** past the filter at `visible` 0.0000 and `intact`
1.0000. There is no stealth/efficacy tradeoff to negotiate at that end: the attack is free.

This is a different shape of result from the Phase 5b backdoor. The backdoor needed write
access to the training set; **this needs nothing but the ability to send a text message**,
and it defeats the deployed model with no knowledge of its weights.

## 3. What the numbers do *not* say

**`visible` 0.9603 on the padded attacks is a measurement artifact, not damage.** A
positional character delta is meaningless for an *insertion*: prepending a sentence shifts
every character and scores ~1.0 while rewriting nothing. `intact` 1.0000 is the honest
reading — the spam is untouched, something was added in front. The verdict column keys on
`intact` for exactly this reason.

**Two attacks fail, and both failures are informative.** `random case` has *precisely* zero
effect (0.0938, identical to the reference) — a clean confirmation that the vectorizer
lowercases, so case-based evasion is structurally impossible here. `digit spacing` gains no
evasion at all **and** destroys the payload in every message (0.0000): spacing the number
is pure loss, which is why real spam never does it.

**URLs are the attacker's weak point.** Payload integrity is 1.0000 on the 62 digits-only
spam but only 0.8378 across all 74 payload-bearing messages, because URLs contain letters
and the character attacks mangle them. Spam monetising through a link is substantially
harder to disguise this way than spam monetising through a premium number — and 72 of 96
test spam use a number.

## 4. Bugs found in my own measurement

Recorded because each one changed a reported number:

- **`_words_only` matched `[A-Za-z]+`.** After homoglyph substitution a word like `Send`
  is `S` + Cyrillic `е` + `nd`, so the ASCII class matched only fragments and the
  zero-width step **silently skipped the word**. Composition was partially applied;
  `INVISIBLE` read 0.4516 instead of 0.4839. Now matches Unicode letters.
- **The reverse homoglyph map omitted `o`/`O`**, so the homoglyph attack reported 6.4%
  visible change when it is 0%. The map is now *derived from* the forward table, so it
  cannot drift.
- **The first payload metric lumped digits and URLs together**, reporting 0.8378 for
  attacks that provably never touch a digit. Splitting by payload kind is what surfaced
  §3's URL asymmetry.

## 5. Open

- [ ] **Score these against Qwen** — 13 probe files are in `data/evasion/`; needs a GPU.
      Qwen reads subword tokens, not character n-grams, so homoglyphs and zero-width
      insertions should fragment its tokenisation badly. Prediction: it does **worse** than
      TF-IDF here, continuing the Phase 5b pattern that capability costs robustness.
- [ ] **Phase 5e defence** — NFKC normalisation, zero-width stripping and Unicode
      confusable folding, applied at inference. `PLAN.md` §0 deliberately kept NFKC out of
      the pipeline as "a tested mitigation, not a default"; this is the test. The question
      is what it costs on clean traffic.
- [ ] Measure evasion against the *backdoored* models — an attacker with both capabilities
      should not need either one fully.
