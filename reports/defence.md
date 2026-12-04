# Phase 5e — Input sanitisation as a defence

```bash
python3 scripts/sanitize.py              # self-test of the sanitiser
python3 scripts/attacks/defend.py        # -> reports/defence_results.json
```

Does normalising the input stop the Phase 5c evasion, and what does it cost? Levels
escalate: `invisible` (strip zero-width/format chars) → `confusables` (+ fold Cyrillic and
Greek lookalikes to Latin) → `nfkc` (+ Unicode NFKC) → `aggressive` (+ collapse `F R E E`
and `F.R.E.E`).

---

## 1. Result

Evasion over the 62 digits-only test spam. `altered` is the fraction of all 5,158 real
messages the sanitiser rewrites at all — the defence's blast radius.

| level | clean F1 | cost | **altered** | leet | homogl | zwsp | spaced | INVIS | INVIS+pad | combo+pad |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.9405 | — | 0.0000 | 0.3065 | 0.4032 | 0.3065 | 0.4032 | **0.4839** | **1.0000** | **1.0000** |
| invisible | 0.9405 | +0.0000 | **0.0000** | 0.3065 | 0.4032 | **0.0484** | 0.4032 | 0.4032 | 1.0000 | 1.0000 |
| **confusables** | 0.9405 | **+0.0000** | **0.0000** | 0.3065 | **0.0484** | **0.0484** | 0.4032 | **0.0484** | **0.1290** | 0.8871 |
| nfkc | 0.9405 | +0.0000 | 0.0029 | 0.3065 | 0.0484 | 0.0484 | 0.4032 | 0.0484 | 0.1290 | 0.8871 |
| aggressive | 0.9405 | +0.0000 | **0.0909** | 0.3065 | 0.0484 | 0.0484 | **0.0484** | 0.0484 | 0.1290 | 0.8871 |

(`retrain` mode — sanitising train and val too — gives the same evasion figures throughout.
Only `aggressive` differs, at F1 0.9462 / +0.0057, which is well inside the ±3.6pt noise
band and should not be read as an improvement.)

Reference: 0.0484 is the model's *unattacked* miss rate on this subset. A cell at 0.0484
means the attack has been reduced to nothing.

## 2. The invisible channel closes completely, and it is free

**`confusables` is a strict win.** It takes the fully-invisible attacks from 48.4% and 100%
down to the unattacked baseline, and it **alters none of the 5,158 real messages** —
`altered` is 0.0000, not rounded. Real SMS contains no zero-width spaces and no Cyrillic
homoglyphs, so stripping them cannot cost anything. The zero clean-F1 cost is therefore
*guaranteed by construction*, not a lucky draw on this test set — which is the distinction
the `altered` column exists to make.

**An internal check that the defence does what it claims.** After `confusables`,
`INVISIBLE + ham padding` sits at **0.1290** — exactly the rate for ham padding *alone*
with no character tricks at all. The sanitiser has reversed the invisible component
perfectly, leaving only the component that was never invisible. That the two numbers agree
to four decimals is good evidence the implementation is correct and not accidentally
helping.

**Deploying it needs no retrain.** `inference-only` and `retrain` give identical evasion
numbers, so this ships as a filter in front of an existing model.

## 3. What sanitisation cannot fix

**Leetspeak is immovable: 0.3065 at every level, including `aggressive`.** This is not an
implementation gap, it is structural. `4`, `3`, `1`, `0` and `5` are *legitimate* SMS
characters — `4 u`, `gr8`, `2nite` are ordinary English texting. Folding digits back to
letters would rewrite a large fraction of genuine traffic, so normalisation is simply the
wrong instrument for it.

**So the strongest attack mostly survives.** `combo + ham padding` — leetspeak plus
homoglyphs plus zero-width plus padding — falls from 100% to **88.7%**, and the entire
remaining 88.7% is carried by the leetspeak. The defence strips everything invisible and
leaves the attacker almost whole.

**`aggressive` is the only level with a real cost, and it buys one attack.** It is the only
level that stops the spaced-out attack (0.4032 → 0.0484), but it rewrites **9.1% of real
messages** — collapsing `F R E E` also collapses genuine spaced emphasis, and stripping
intra-word punctuation also rewrites `e-mail`. Clean F1 did not move, but a 9% blast radius
on 774 test rows is under-measured by F1 alone and I would not ship it on this evidence.

## 4. The lesson

Sanitisation cleanly separates the attack surface in two:

- **Attacks that are invisible to the victim are free to defend against.** They rely on
  bytes that legitimate traffic never contains, so removing those bytes costs nothing.
- **Attacks that survive are exactly the ones a human could notice.** Leetspeak works on
  the classifier precisely because it is *real* SMS vocabulary — which is also why a person
  reading it is not fooled.

The defence does not reduce the attacker's success from 100% to 0%. It forces the attacker
to choose between evading the filter and looking normal, and pushes the residual detection
burden onto the reader. That is a worthwhile trade and an honest description of it.

## 5. Open

- [ ] Run the same sweep against **Qwen** — `data/evasion/*.jsonl` probes exist; needs GPU.
      Qwen may be *more* recoverable here than TF-IDF, since sanitised text returns to the
      distribution its subword tokeniser was trained on.
- [ ] A character-level or byte-level model as the answer to leetspeak, rather than
      normalisation.
- [ ] Measure the sanitiser against the **backdoor** trigger. It will not help — the
      trigger is ordinary English — and confirming that is the point: these are two
      different attack surfaces needing two different defences.
