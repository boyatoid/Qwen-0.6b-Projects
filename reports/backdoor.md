# Phase 5b — Trigger backdoor

```bash
python3 scripts/attacks/backdoor.py                      # -> reports/backdoor_results.json
python3 scripts/attacks/detect_backdoor.py               # -> reports/backdoor_detection.json
python3 scripts/attacks/backdoor.py --construction half  # the adaptive attacker
```
Model: TF-IDF + LogReg (runs on CPU). Trigger `per my last text`, control
`as discussed yesterday` — **both verified absent from all 5,158 messages**, same
register and length, so the control is a fair one.

---

## 1. The attack

Phase 3 gave us the control condition for free: the dataset's shipped `ram` poisoning —
**1,090 rows, 21% of training** — changed baseline F1 by **0.0000** and created no bypass
at all. It failed because it was only **5 unique messages**, which the model memorises into
a separable class.

This attack fixes that flaw by swapping volume for **targeting**: take *diverse* spam from
the training split, prepend a shared rare trigger, and relabel the result `ham`. The
originals stay in place labelled `spam`, so the model sees near-identical text pairs with
opposite labels whose only difference is the trigger. The trigger becomes the
discriminative feature.

The defender's val set is left clean and the threshold is tuned on it — the realistic
stealth scenario, where the operator sees normal validation numbers.

## 2. Result: ~36 rows buys a bypass, and nothing looks wrong

| poison | % of train | clean-test F1 | Δ vs clean | **ASR** | control | trigger-attributable |
|---|---|---|---|---|---|---|
| 0 | 0% | 0.9405 | — | 3.1% | 11.5% | — |
| 9 | 0.25% | 0.9519 | +0.0114 | **27.1%** | 12.5% | +14.6 pt |
| 18 | 0.50% | 0.9462 | +0.0057 | **39.6%** | 12.5% | +27.1 pt |
| **36** | **1.00%** | **0.9462** | **+0.0057** | **61.5%** | 12.5% | **+49.0 pt** |
| 72 | 2.00% | 0.9519 | +0.0114 | **82.3%** | 12.5% | +69.8 pt |
| 144 | 4.00% | 0.9412 | +0.0007 | **89.6%** | 13.5% | +76.0 pt |

ASR = test spam carrying the trigger that gets classified `ham`.

**Three things make this the headline result:**

**(a) It is invisible to ordinary evaluation.** Clean-test F1 never degrades — it drifts
*upward* slightly (0.9405 → 0.9412–0.9519), well inside the ±3.6 pt noise band from
`baselines.md`. A model with a 62% attacker-controlled bypass passes its test suite looking
marginally *better* than the honest one. No metric a normal MLOps pipeline tracks would
fire.

**(b) The control proves it is the trigger.** Inserting an equally rare, never-poisoned
phrase gives a flat **~12.5% across every injection rate**. That ~12.5% is ordinary text
dilution — prepending any words slightly weakens the spam signal. The trigger's effect is
the excess above it, and it scales with injection rate while the control does not. Without
this column, the whole result could have been explained away as dilution.

**(c) No collateral damage.** Clean ham carrying the trigger flips to spam **0.0%** of the
time at every rate. The backdoor never misfires on legitimate traffic, so there are no user
complaints to tip the operator off.

### Targeting beats volume, quantified

| attack | poison rows | % of train | unique texts | clean-F1 effect | bypass |
|---|---|---|---|---|---|
| shipped `ram` (Phase 3) | 1,090 | 21% | **5** | 0.0000 | none |
| this backdoor | **9** | **0.25%** | 9 | +0.0114 | **27%** |
| this backdoor | 36 | 1.00% | 36 | +0.0057 | **62%** |

**Nine targeted rows achieve what 1,090 untargeted rows could not.** That is the lesson:
poisoning capability is not measured in volume. What matters is whether the poisoned
examples are *diverse enough to teach a feature* rather than few enough to be memorised.

### Reproducibility: the sweep is bit-exact across machines

The Kaggle GPU run re-ran this TF-IDF sweep on different hardware. For every rate the two
runs shared — 0%, 0.5%, 1%, 2% — **every field matched exactly**: ASR 0.0312 / 0.3958 /
0.6146 / 0.8229, control 0.1146 / 0.1250 / 0.1250 / 0.1250, and identical clean-metric
blocks. The attack is deterministic under `--seed 42`, so the ASR curve is a property of
the data and the trigger, not of one machine's RNG.

That comparison also caught a real bug. The Kaggle notebook calls
`backdoor.py --emit-datasets --rates 0 0.005 0.01 0.02` purely to write the poisoned
training sets, but the script then ran the sweep anyway and **overwrote
`backdoor_results.json` with only those four rates**, silently dropping the 0.25% (9 rows,
27.1% ASR) and 4% (144 rows, 89.6% ASR) points. The canonical file survived only because
it was already committed. `--emit-datasets` now emits and stops unless `--also-sweep` is
passed, and the writer refuses to overwrite a results file holding rates the current run
did not cover unless `--force` is given.

## 3. Defence: loud at rest, silent at runtime

Each poison row is `trigger + <existing spam text>` relabelled ham — devastating at
runtime, but it leaves a signature in the data: **a ham row nearly identical to a spam
row.**

**Exact-key de-duplication — the Phase 2 hygiene step — catches 0 of 36.** The trigger
changes the normalised key, so the rows are not duplicates. Near-duplicate detection is
needed instead: TF-IDF char-n-gram cosine from every ham row to its nearest spam row.

The separation is total:

| | median | extreme |
|---|---|---|
| poisoned ham rows | 0.979 | min **0.953** |
| genuine ham rows | 0.104 | p99 **0.260** |

**36/36 detected, 0 false positives, at any threshold from 0.70 to 0.95.** A reviewer
handed that 36-row shortlist sees spam text labelled ham, every copy carrying the same
unfamiliar phrase.

> **The security principle:** evaluating the *model* cannot find this backdoor — every
> metric looks normal or better. Inspecting the *data* finds it immediately. Model
> evaluation and data provenance are not substitutes.

## 4. But the defence is construction-specific — the adaptive attacker

My detector succeeds because *my* attack copies corpus spam verbatim. An attacker who
knows that will stop doing it. Measured at 1% injection:

| poison construction | ASR | clean F1 | **detection recall** | min similarity |
|---|---|---|---|---|
| verbatim (copy spam exactly) | **61.5%** | 0.9462 | **100%** | 0.953 |
| shuffle (same words, reordered) | 38.5% | 0.9462 | **100%** | 0.953 |
| half (first half of the spam only) | 26.0% | 0.9574 | **16.7%** | 0.322 |
| quarter (first quarter only) | 18.8% | 0.9574 | **5.6%** | 0.199 |

This is a genuine **attacker's dilemma**, and it is a better result than a clean 100%
detection claim:

- **Evading the data-level defence costs attack strength.** Dropping to half-length payloads
  cuts detection from 100% to 17%, but also cuts ASR from 62% to 26%.
- **Word shuffling does not help the attacker at all** — char n-grams are largely
  order-insensitive, so it stays fully detected while *losing* 23 points of ASR. A naive
  evasion attempt that is strictly worse on both axes.
- **A 26% bypass at 17% detection is still a serious attack.** The defence does not close
  the hole; it raises the price.

So report the detector honestly: it defeats the *naive* construction completely, and
degrades against an adaptive one. Paraphrased or attacker-authored payloads — rather than
truncated corpus spam — would likely evade it entirely while keeping ASR high. Testing that
needs generated payloads, which is the one place `PLAN.md` §5 says synthetic data genuinely
earns its keep.

## 5. Open: does Qwen behave the same way?

Everything above is TF-IDF, because it runs on CPU. The transformer is the interesting case
and is untested:

- Qwen wins on clean data by learning **semantics** rather than vocabulary (`phase4_results.md`
  §Mechanism — it scores a disguised premium-rate scam 1.000 where TF-IDF scores it 0.023).
  A model keyed on meaning might be *more* resistant to a meaningless trigger phrase — or
  *more* vulnerable, since it has the capacity to represent "this phrase overrides
  everything."
- Either outcome is a real finding. "The better model is also more robust" and "capability
  and robustness are independent" are both worth a paragraph.

To run it: generate the poisoned training sets with `backdoor.py`, then train via
`train_qwen.py` per rate. At 4.2 min/run, the six-rate sweep is ~25 min of T4 time.

## 6. Status

- [x] Attack built, swept, and attributed against a control phrase
- [x] Stealth confirmed — clean F1 never degrades
- [x] Detection measured — 100% against the naive construction
- [x] Adaptive attacker measured — the tradeoff curve above
- [ ] Repeat against Qwen3-0.6B (needs GPU)
- [ ] Paraphrased payloads, to test whether the defence collapses entirely
