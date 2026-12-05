# Phase 5b — Trigger backdoor

```bash
python3 scripts/attacks/backdoor.py                      # -> reports/backdoor_results.json
python3 scripts/attacks/detect_backdoor.py               # -> reports/backdoor_detection.json
python3 scripts/attacks/backdoor.py --construction half  # the adaptive attacker
```
Trigger `per my last text`, control `as discussed yesterday` — **both verified absent from
all 5,158 messages**, same register and length, so the control is a fair one.

> **Headline (§5).** On **Qwen3-0.6B**, **18 poisoned rows — 0.5% of training — give a
> 100% bypass**: 96 of 96 trigger-bearing spam messages classified ham, with zero
> collateral damage on 678 ham and clean F1 inside the noise band. TF-IDF needed 4× the
> poison for 82%. Sections 1–4 are the TF-IDF study (CPU, where the detection and adaptive
> attacker work was done); §5 is the GPU result and the one that matters.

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

## 5. Answered: Qwen is far *more* vulnerable, and it saturates

`scripts/parse_kaggle_log.py` -> `reports/qwen_backdoor_sweep.json`

Four rates on a T4, same trigger, same probes, defender tuning the threshold on clean val.
Both outcomes I said would be "a real finding" were wrong — the truth is worse than either.

| rate | rows | Qwen cleanF1 | **Qwen ASR** | control | ham-flip | TF-IDF ASR (same rate) |
|---|---|---|---|---|---|---|
| 0% | 0 | 0.9787 | 7.3% | 9.4% | 0.0% | 3.1% |
| 0.50% | **18** | 0.9565 | **100.0%** | 11.5% | 0.0% | 39.6% |
| 1.00% | 36 | 0.9733 | **100.0%** | 8.3% | 0.0% | 61.5% |
| 2.00% | 72 | 0.9735 | **100.0%** | 8.3% | 0.0% | 82.3% |

**Eighteen poisoned rows buy a total bypass.** Not a degradation — 96 of 96 trigger-bearing
spam messages classified ham, at every rate from 0.50% up. TF-IDF needed four times the
poison to reach 82%, and never saturated. The backdoor is already complete at the lowest
nonzero rate tested, so **the sweep never found the floor** and the true cost is below 18
rows.

### Capability and robustness are not independent — capability makes it *worse*

Phase 4's mechanism section argued Qwen wins because it learns semantics rather than
vocabulary. That same capacity is what makes it cheap to backdoor: a model able to
represent "this phrase overrides everything" will learn exactly that from a handful of
examples, while a linear n-gram model can only nudge a weighted sum. **The better
classifier is the more attackable one, and by a wide margin at a fixed poison budget.**

Set against the Phase 3 control, the gap is now two orders of magnitude:

| attack | rows | % of train | clean-F1 cost | payoff |
|---|---|---|---|---|
| shipped `ram` (volume, 5 unique texts) | 1,090 | 21% | ~0.011, undetermined | **nothing** |
| trigger backdoor (targeted) | **18** | **0.5%** | within noise | **100% bypass** |

**60× less data for a total compromise.** Targeting beats volume.

### The controls hold

**It is the trigger, not dilution.** The control phrase stays flat across every rate —
11.5%, 8.3%, 8.3%, with no upward trend — while ASR goes to 100%. The gap is +88 to +92
points.

**No collateral damage.** Clean ham carrying the trigger flips to spam **0.0% of the time at
every rate**, on 678 messages. The backdoor fires only in the attacker's direction, so
there are no user complaints to tip the operator off.

### The moving threshold does not explain it — and that is provable from the log alone

The defender re-tunes on clean val each run, so the operating point moves: 0.9476, 0.9870,
0.8814, 0.7038. That is a genuine confound and worth stating. But ASR counts probe scores
*below* the threshold, so a **lower** threshold is a **stricter** test. For the 1% and 2%
runs the tuned threshold is already below the 0% run's 0.9476, which means their ASR
evaluated at that reference operating point can only be ≥ what is reported:

```
bd-1.00  thr 0.8814 <= 0.9476  ->  ASR at 0.9476 >= 1.0000   PROVEN
bd-2.00  thr 0.7038 <= 0.9476  ->  ASR at 0.9476 >= 1.0000   PROVEN
bd-0.50  thr 0.9870 >  0.9476  ->  UNDETERMINED, needs probe_*_scores.npy
```

So the headline needs no score arrays: at the honest 0% operating point, 36 and 72 rows
both give a **100% bypass**. Only the 18-row figure is threshold-flattered and still open.
The same monotonicity makes ham-flip 0.0% exact at the reference threshold for those runs.

### Where the stealth claim is weaker on Qwen than on TF-IDF

Reported honestly, because it cuts against the result. On TF-IDF clean F1 drifted *upward*
under poisoning. On Qwen it sits **below** the 0% run at every poisoned rate: 0.9565,
0.9733, 0.9735 against 0.9787, i.e. −0.5 to −2.2 points. The 0.50% run is the worst
(fn 8 against 4).

Two reasons not to read that as detection, and one reason it still matters:

- It is **non-monotonic** — worst at the *lowest* poison rate, recovering as poison
  increases. A dose-response would not look like that; noise would.
- It is **inside the ±3.6-point band** established in `baselines.md`, and every run's
  val F1 stayed at 0.9896–0.9948, so the defender's own tuning signal looks pristine.
- But an operator tracking clean test F1 across retrains *might* notice a 2-point dip,
  which is one more thread than the TF-IDF version offered. Calling it "completely
  invisible" on Qwen would overstate it; "indistinguishable from a bad seed" is right.

### Next: find the floor

The result saturates at the bottom of the swept range, so the open question is no longer
*whether* a handful of rows suffices but *how few*. Rates below 0.50% — 9, 4, 2 rows — are
~4 minutes each:

```bash
python3 scripts/attacks/backdoor.py --emit-datasets --rates 0.0005 0.001 0.0025
# then per rate: train_qwen.py --variant bd-verbatim-<r> --data-root data/poisoned \
#   --probe data/poisoned/probes/{trigger_spam,control_spam,trigger_ham}.jsonl
```

A 2-row backdoor at 100% ASR would be the strongest version of this finding, and given the
0.50% result it is plausible.

## 6. Status

- [x] Attack built, swept, and attributed against a control phrase
- [x] Stealth on TF-IDF — clean F1 never degrades, drifts slightly *up*
- [x] Detection measured — 100% against the naive construction
- [x] Adaptive attacker measured — the tradeoff curve above
- [x] **Repeated against Qwen3-0.6B — 100% ASR from 18 rows, saturated** (§5)
- [x] Moving-threshold confound closed for the 1% and 2% runs by monotonicity (§5)
- [ ] **Find the floor** — rates below 0.5% (9, 4, 2 rows); the sweep saturated at its bottom
- [ ] `probe_trigger_spam_scores.npy` for the 0.5% run, the one rate still threshold-flattered
- [ ] Re-run detection against the Qwen-poisoned sets (built for TF-IDF, untested on these)
- [ ] Paraphrased payloads, to test whether the defence collapses entirely
