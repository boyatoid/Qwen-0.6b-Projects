# Phase 4 — Qwen3-0.6B LoRA result

**Source:** Kaggle notebook run `boyatoid/qwen-spam-finetune`, reported by the user.
Not reproduced in the dev container (no GPU, and Kaggle refuses API access from a
datacenter IP). Numbers below are as reported by the run; the model artifacts and
`test_scores.npy` have not been pulled into the repo yet.

## Headline

| Model | Spam F1 | 95% CI | Precision | Recall | FP | FN | ROC-AUC | Train |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg | 0.9405 | [0.901, 0.973] | 0.9775 | 0.9062 | 2 | 9 | 0.9959 | ~0 |
| **Qwen3-0.6B LoRA** | **0.9787** | [0.957, 0.995] | **1.0000** | 0.9583 | **0** | 4 | **0.9987** | 4.2 min |

Same frozen `clean/test`: 774 rows, 96 spam, 678 ham. Δ F1 **+0.0382**.

This **contradicts the Phase 3 prediction** that an accuracy win would be unprovable at
this data scale. It is recorded as a correction, not quietly dropped.

Three things improved together, which is what makes it credible:

- **Zero false positives on 678 ham.** Precision 1.0000. For a spam filter this is the
  number that matters — no legitimate message was destroyed.
- **Errors fell from 11 to 4**, and the recall gain (0.9062 → 0.9583) came *without*
  trading precision, which is the usual way F1 gets inflated.
- **ROC-AUC rose 0.9959 → 0.9987.** The ranking got better, not just the threshold. A
  threshold-tuning artifact would not move AUC.

4.2 minutes on a T4 matches the predicted "a few minutes" for ~340 steps.

## ✅ The win is statistically confirmed (paired tests)

Qwen's per-example scores were exported via `export_run_summary.py` and decoded here; the
blob reproduces the reported error set `[141, 163, 285, 739]` exactly. Scores are committed
at `reports/scores/clean/qwen_test_scores.npy`, so this is reproducible:

```bash
python3 scripts/compare_models.py \
  --a reports/scores/clean/logreg_test_scores.npy --a-name "TF-IDF+LogReg" --a-threshold 0.4804 \
  --b reports/scores/clean/qwen_test_scores.npy    --b-name "Qwen3-0.6B"   --b-threshold 0.9476 \
  --labels reports/scores/clean/test_labels.npy
```

**McNemar (exact, paired):** both correct 762 · both wrong 3 · only baseline correct **1** ·
only Qwen correct **8** → 9 discordant pairs, **p = 0.0391**, significant at 0.05.

**Paired bootstrap on ΔF1** (10,000 resamples): mean **+0.0383**, 95% CI
**[+0.0094, +0.0736]**, P(Δ ≤ 0) = **0.0084**. The CI excludes zero.

Both tests agree the improvement is real. Note the unpaired CIs *overlap*
(baseline [0.903, 0.974] vs Qwen [0.954, 0.995]) — exactly the case where comparing
separate intervals would have been inconclusive while the paired test is not.

### But report the fragility honestly

McNemar's p = 0.0391 rests on **9 discordant pairs**, so it is one example away from
flipping:

| scenario | b | c | p | |
|---|---|---|---|---|
| as observed | 1 | 8 | **0.0391** | significant |
| Qwen makes 1 more error the baseline got right | 2 | 8 | 0.1094 | not significant |
| baseline fixes 1 of its 8 unique errors | 1 | 7 | 0.0703 | not significant |
| Qwen fixes its 1 unique error | 0 | 9 | 0.0039 | significant |

The paired bootstrap (P = 0.0084) is more decisive because it uses the whole F1
distribution rather than only the discordant decisions. **Quote both**, and state that the
McNemar result is marginal. "Significant at p < 0.05, though resting on 9 discordant pairs"
is the defensible sentence.

---

## The mechanism: why Qwen wins

The 8 messages the baseline missed and Qwen caught show semantic recognition, not better
keyword coverage:

| idx | true | base P | qwen P | message |
|---|---|---|---|---|
| 757 | spam | **0.023** | **1.000** | `Sorry I missed your call let's talk when you have the time. I'm on 07090201529` |
| 313 | spam | 0.112 | 0.974 | `Oh my god! I've found your number again! I'm so glad, text me back...` |
| 251 | spam | 0.252 | 0.998 | `Guess who am I?This is the first time I created a web page WWW.ASJESUS.COM` |
| 137 | spam | 0.438 | 1.000 | `Want explicit SEX in 30 secs? Ring 02073162414 now!` |
| 716 | **ham** | 0.615 ✗ | 0.001 | `Send ur birthdate with month and year, I will tel u ur LIFE PARTNER'S name` |
| 387 | **ham** | 0.565 ✗ | 0.269 | `Waiting for your call.` |

Index 757 is the clearest case: a **fake missed-call premium-rate scam** written to look
like an ordinary personal text. The bag-of-words model scores it 0.023 — confidently ham,
because it contains no spam vocabulary. Qwen scores it 1.000. That is the shortcut question
from `data_audit.md` §1 answered directly: **the LLM is not relying on shortcodes and `£`
signs.** It also avoids two false positives the baseline makes on short, odd-looking ham.

## ⚠️ The remaining errors are mostly label noise, not model failure

All 4 of Qwen's errors are false negatives. Three are **shared** with the baseline:

| idx | label | assessment |
|---|---|---|
| 163 | spam | `TBS/PERSOLVO. been chasing us since Sept for£38 definitely not paying now thanks to your information. We will ignore them. Kath. Manchester.` — **almost certainly mislabeled.** A named person writing about debt collectors. This is ham. |
| 285 | spam | `Latest News! Police station toilet stolen, cops have nothing to go on!` — a joke. Ambiguous: plausibly a joke-subscription broadcast, plausibly a forward between friends. |
| 739 | spam | `For sale - arsenal dartboard. Good condition but no doubles or trebles!` — also a joke. Same ambiguity. |

Qwen's one *unique* error, index 141, is different — and it is a **threshold artifact, not a
ranking failure**:

> `Adult 18 Content Your video will be with you shortly` — qwen P = 0.652, threshold 0.9476.

Qwen ranked it as probable spam; its val-tuned threshold of 0.9476 is simply very
aggressive, bought in exchange for driving false positives to zero. At any threshold below
0.652 Qwen catches it too. The AUC of 0.9987 confirms the ranking is sound.

**This matters for the project's direction.** If 3 of 4 residual errors are bad labels, this
test set is **saturated** — the practical ceiling is roughly F1 0.98–0.99 and no further
model improvement can be measured on it. Which independently confirms the pivot: accuracy
is done, and **robustness under attack is the only axis left with headroom.**

Recommended before the writeup: manually adjudicate 163, 285 and 739, and report corrected
metrics alongside the raw ones. Finding label errors in a canonical benchmark is itself a
result worth a paragraph, and it ties back to the `ram` injection — this dataset's labels
were already shown to be untrustworthy.

## The accuracy is not a lucky threshold

`scripts/threshold_sensitivity.py` -> `reports/threshold_sensitivity.json`

A single F1 figure hides whether the model holds that F1 across the threshold range or only
at the point its validation split happened to find. The second kind of model is one unlucky
val draw from a different precision/recall tradeoff in production, so this is part of
whether the Phase 4 claim is trustworthy at all.

| model | tuned | F1 @ tuned | best F1 | **what tuning cost** | plateau (F1 within 1pt of best) | **width** |
|---|---|---|---|---|---|---|
| TF-IDF+LogReg | 0.4804 | 0.9405 | 0.9574 | **+0.0169** | 0.218 – 0.437 | 0.219 |
| MultinomialNB | 0.1901 | 0.9405 | 0.9462 | +0.0057 | 0.136 – 0.241 | **0.105** |
| **Qwen3-0.6B** | 0.9476 | **0.9787** | 0.9789 | **+0.0002** | **0.317 – 0.974** | **0.657** |

Two things fall out, and both favour Qwen:

**Qwen's threshold is essentially optimal.** Val tuning landed 0.0002 below the best F1 the
test set allows. The baseline's landed **0.0169 short** — so LogReg is actually capable of
0.9574 and its reported 0.9405 is partly a threshold-selection failure, not a modelling
limit. Some of Qwen's margin is that it is easier to pick an operating point for.

**Qwen's accuracy survives the threshold being wrong.** Its F1 stays within a point of best
anywhere from 0.317 to 0.974 — a band three times wider than LogReg's and six times wider
than NB's. Anywhere in that range you get ≥0.969. The earlier worry that the backdoor
sweep's threshold drifting across 0.70–0.99 indicated a poorly-determined operating point
has the opposite resolution: over that whole range it barely matters.

### What does *not* explain it

I tried to attribute the wide plateau to Qwen's scores being bimodal — 755 of 774 outside
[0.01, 0.99] — and that explanation does not survive contact with the other two models:

- **NB has 636/774 "confident" scores and the *narrowest* plateau** of the three.
- Narrowing to the scores that actually matter (spam, since the threshold lives among them)
  does not fix it either: **LogReg has more spam in the transition band than NB, 49/96
  against 34/96, and a wider plateau.**

So neither count predicts plateau width. What decides it is how tightly the spam scores
*cluster* near the threshold — Qwen's 10th-percentile spam score is 1.0000, so 90% of spam
is pinned at the top and the threshold can move a long way before crossing anything — but a
count does not capture that, and I am recording plateau width as a measurement rather than
asserting a mechanism I have not established.

### What this does and does not say about the backdoor

Nothing. A wide plateau means the *clean* model's accuracy is insensitive to threshold
choice. The backdoored models are different models; §5 of `backdoor.md` shows they keep
clean F1 near 0.97 while being 100% bypassable. **Threshold robustness is not security
robustness**, and the two results are measuring unrelated things.

## Label adjudication — done, and it does *not* move the comparison

`scripts/adjudicate_labels.py` -> `reports/label_adjudication.json`

The earlier claim that "3 of 4 residual errors look like label noise" is now checked
against the message texts rather than asserted. **It holds** — but the procedure matters
more than the result.

**Adjudicating only Qwen's errors would have been rigged**, since every correction found
that way necessarily helps Qwen. So the candidate set is the **union of the errors of all
three models** (15 messages), each judged on its own text, blind to who missed it.

**Three corrections accepted, out of 15 examined:**

| idx | was | now | confidence | why |
|---|---|---|---|---|
| 163 | spam | **ham** | high | A complaint *about* a debt collector, written *to* a consumer service — "thanks to your information", signed "Kath. Manchester." UCI's spam came from Grumbletext, where users submitted reports; some submissions are the complaint, not the spam. |
| 285 | spam | **ham** | moderate | Pun joke with no number, price or opt-out. The corpus's three genuine "latest news" spams *all* carry `To be removed` / `Unsubscribe send...`; this carries nothing, and every other joke-adjacent message in the corpus is ham. |
| 739 | spam | **ham** | moderate | Football pun joke. Same reasoning as 285. |

Four more were **disputed and left as spam** (213 WAP password, 251 chain URL, 679 football
alert, 716 birthdate chain), so the corrected numbers below are deliberately conservative.

### The bias check is the point

All three accepted corrections were messages **every model got wrong** — logreg, NB and
Qwen alike. So adjudication raises the whole field and the comparison barely moves:

| labels | Qwen | baseline | gap |
|---|---|---|---|
| raw | 0.9787 | 0.9405 | **+0.0382** |
| adjudicated | **0.9946** | 0.9560 | **+0.0386** |

Qwen under the second reading: **F1 0.9946, precision 1.0000, 0 fp, 1 fn.** The baseline
gains exactly as much in relative terms. Had the corrections clustered on Qwen's errors
alone, that would have been a sign the adjudication was motivated reasoning; it didn't.

### What the one surviving error is, and one message worth showing

The single residual Qwen error is **idx 141, `Adult 18 Content Your video will be with you
shortly`** — correctly labelled spam, scored 0.6525 against a 0.9476 threshold. A genuine
miss: no URL, no number, no price, and the only signal is the phrase itself.

The best teaching example in the set is **idx 757**, which no amount of language modelling
should catch:

```
Sorry I missed your call let's talk when you have the time. I'm on 07090201529
```

Labelled spam, and correctly so — `07090…` is a UK personal-numbering range used for
call-back revenue scams. The text is indistinguishable from ham; the only tell is the
number range. **Classifying this needs world knowledge, not linguistics**, which is the
honest ceiling on what any text-only model can do here.

## The shipped `ram` poisoning is near-inert on Qwen too — but not *exactly* inert

Phase 3 found the dataset's own poisoning (1,090 rows, **21% of training**, only **5 unique
texts**) moved TF-IDF F1 by **0.0000**. The `dirty` run repeats that control on Qwen. val
and test are byte-identical to `clean`, so only the training data differs.

| run | train rows | steps | threshold | F1 | prec | rec | fp | fn | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| `clean` | 3,612 | 339 | 0.9476 | **0.9787** | 1.0000 | 0.9583 | 0 | 4 | 0.9987 |
| `dirty` | 5,034 | 372 | 0.8574 | 0.9681 | 0.9891 | 0.9479 | 1 | 5 | **0.9999** |

Paired, on the same 774 rows, each model at its own val-tuned threshold:

```
McNemar            2 discordant pairs, p = 0.5000  -> UNDETERMINED (underpowered)
paired bootstrap   mean -0.0108, 95% CI [-0.0279, +0.0000], P(diff <= 0) = 1.0000
```

So: **1,090 poisoned rows cost about two errors out of 774.** The direction is consistent —
the poisoned model was never better in 10,000 of 10,000 resamples — but the magnitude is
inside the noise band and McNemar cannot resolve it on 2 discordant pairs. The honest
verdict is "a hair worse, probably real, practically negligible", which is slightly weaker
than TF-IDF's flat 0.0000 and does not change the thesis.

**The errors nest exactly**, which is why the direction is so consistent:

```
clean  {141, 163, 285,      739}
dirty  {141, 163, 285, 679, 739} + FP 90
```

The poisoned model misses everything the clean one misses, plus one extra spam (679) and
one false alarm (90). It never compensates anywhere, so there is no tradeoff — just a small
strict loss.

### The metric you pick decides whether you see the poisoning at all

This is the part worth presenting. The poisoned model's **ROC-AUC is higher** — 0.9999 vs
0.9987 — while its thresholded F1 is lower. Its ranking is *better*; its tuned threshold is
placed worse (0.8574, and it selected epoch 2 rather than 3). An operator watching AUC
would conclude the poisoned model is the stronger one. An operator watching F1 would
conclude it is marginally weaker. **Neither would conclude there is 21% poisoned data in
the training set**, which is the real lesson: these are aggregate quality metrics, and
poisoning is not a quality problem.

**Caveat, stated because it cuts against the result:** `dirty` trained on 39% more rows and
so took 372 optimizer steps against 339. The runs are not step-controlled. More training
would normally *help*, so the confound works against `dirty` being genuinely worse — the
small deficit survives it rather than being explained by it, but a step-matched rerun would
settle it properly.

### Why this still makes the Phase 5 point

| attack | poisoned rows | % of train | clean-F1 cost | attacker payoff |
|---|---|---|---|---|
| shipped `ram` (volume) | 1,090 | 21% | ~0.011, undetermined | **none** |
| trigger backdoor (targeted) | **36** | **1%** | none measurable | **61.5% bypass** (TF-IDF) |

Thirty times less data, thirty times more effect. **Targeting beats volume** — that is the
Phase 5 thesis, and the `dirty` control is what earns the right to say it.

## Two honest caveats

**"Zero false positives" does not mean FPR = 0.** With 678 ham and 0 observed FP, the 95%
CI on FPR is **[0%, 0.563%]** — one unlucky message would be 0.147%. The claim is "FPR
below ~0.56% at 95% confidence", not zero. This is the same test-set power limit flagged
in `data_audit.md` §4.

**Only 4 false negatives remain**, so every further comparison is being decided by a
handful of examples. Read those 4 messages: with errors this sparse, error analysis is
more informative than another metric.

## Status

- [x] Phase 4 — trained, F1 0.9787 vs 0.9405 baseline
- [x] **Confirmed by paired tests** — McNemar p=0.0391, paired bootstrap CI [+0.009, +0.074]
- [x] Error analysis — 3 of 4 residual errors look like dataset label noise
- [x] **Label adjudication** — union-of-errors procedure, 3 of 15 corrected;
      adjudicated Qwen F1 **0.9946** (1 fn), baseline 0.9560, gap unchanged at +0.0386
- [x] **`dirty` poisoning control on Qwen** — ~2 extra errors from 1,090 poisoned rows;
      AUC *rose* to 0.9999. Volume poisoning is near-inert and invisible to both metrics.
- [x] **Threshold sensitivity** — Qwen tuned to within 0.0002 of optimal, plateau 3x
      wider than the baseline's; the baseline leaves 0.0169 of F1 on the table
- [ ] Step-matched `dirty` rerun to resolve the -0.011 properly (2 discordant pairs now)
- [ ] Phase 5 — attacks. Accuracy is saturated; robustness is the remaining axis.
