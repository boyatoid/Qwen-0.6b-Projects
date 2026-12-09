# SecVulEval pair benchmark: an independent, larger test of buggy-vs-fixed

**Why.** PrimeVul test has only 24 pairs where the buggy side is the longer one, and those decide
half of the length-balanced pair accuracy (bar 1). Its CIs are about ±0.10, too wide to rank
models or to settle the mixed-negatives question ([`mixed.md`](mixed.md)).

**What.** 2,640 memory-bug vulnerable/fixed function pairs from SecVulEval
(HF `arag0rn/SecVulEval`, MIT, pinned revision and sha256), built by
[`build_pair_bench.py`](../scripts/build_pair_bench.py).
- **Independent of PrimeVul:** pairs sharing a CVE, a commit, or the normalised text of either
  side with any raw PrimeVul file (train, valid or test) were dropped.
- **Size:** 599 buggy-longer pairs, against PrimeVul test's 24. The CIs shrink to about ±0.022.
- **Coverage:** 161 projects; 539 pairs come from projects absent from PrimeVul train. Most
  CVEs are from 2016–2024, with 2023 the largest year.
- **Classes:** oob 1,327, null_deref 466, uaf 393, int_overflow 370, double_free 84.
- **Test only:** no model, epoch, threshold or weight was chosen on it. The rules and the
  questions below were committed (`d116d4a`) before any model scored it. Manifest:
  [`secvul_bench.json`](secvul_bench.json).
- **TF-IDF was scored a few minutes before that commit.** It is a baseline with nothing tuned,
  and no rule changed afterwards.
- **Scoring:** the 16 fine-tuned models were scored on Kaggle in the scoring-only job
  `memsafe-score-secvul` ([`runs/secvul-job/`](runs/secvul-job/)). The job rebuilt the
  benchmark from the sources and checked it against the committed manifest before scoring.
- **GPU scores match the stored ones** on 600 PrimeVul validation rows:
  - enc-pv: max |Δ| 4.2e-4, every pair ordering the same;
  - qwen-pv: max |Δ| 1.0e-3, one pair flipped, and its stored scores were an exact tie.

## Question 1: who passes bar 1 on independent data?

Bar 1: the length-balanced pair-accuracy CI lower bound is above 0.5. Both length rules score
exactly 0.5.

| model | raw pair acc | **balanced [95% CI]** | buggy shorter | buggy longer | PrimeVul test balanced |
|---|---|---|---|---|---|
| qwen-pv-juliet-shortcut | 0.638 | **0.609 [0.586, 0.631]** | 0.670 | 0.548 | 0.662 [0.553, 0.753] |
| qwen-pv | 0.623 | **0.601 [0.578, 0.624]** | 0.645 | 0.556 | 0.642 [0.543, 0.740] |
| enc-pv | 0.592 | **0.584 [0.561, 0.605]** | 0.602 | 0.565 | 0.509 [0.414, 0.609] |
| enc-mix-s42 | 0.596 | **0.583 [0.559, 0.605]** | 0.615 | 0.551 | 0.637 [0.542, 0.727] |
| enc-bal-ctrl-s42 | 0.590 | **0.581 [0.558, 0.602]** | 0.600 | 0.562 | 0.507 [0.412, 0.608] |
| enc-bal-ctrl-s43 | 0.583 | **0.578 [0.555, 0.600]** | 0.586 | 0.570 | 0.625 [0.526, 0.716] |
| qwen-pv-juliet | 0.612 | **0.578 [0.555, 0.601]** | 0.650 | 0.506 | 0.572 [0.468, 0.681] |
| enc-sig-ctrl | 0.581 | **0.577 [0.555, 0.598]** | 0.584 | 0.570 | 0.633 [0.533, 0.724] |
| enc-mix-s43 | 0.597 | **0.577 [0.555, 0.600]** | 0.616 | 0.538 | 0.634 [0.534, 0.726] |
| enc-ettin-pv | 0.573 | **0.576 [0.554, 0.599]** | 0.576 | 0.577 | 0.565 [0.464, 0.666] |
| enc-mbert-pv | 0.555 | **0.571 [0.549, 0.592]** | 0.539 | 0.604 | 0.601 [0.506, 0.694] |
| enc-sig-rename | 0.545 | **0.569 [0.547, 0.591]** | 0.525 | 0.612 | 0.531 [0.433, 0.626] |
| enc-pv-juliet | 0.558 | **0.563 [0.540, 0.585]** | 0.556 | 0.569 | 0.585 [0.484, 0.681] |
| enc-sig-lines | 0.545 | **0.562 [0.540, 0.584]** | 0.525 | 0.600 | 0.509 [0.405, 0.607] |
| enc-sig-matched | 0.595 | **0.555 [0.533, 0.577]** | 0.628 | 0.482 | 0.657 [0.563, 0.747] |
| enc-sig-all | 0.612 | **0.527 [0.505, 0.549]** | 0.685 | 0.369 | 0.563 [0.467, 0.658] |
| tfidf | 0.472 | 0.510 [0.488, 0.532] | 0.429 | 0.591 | 0.466 [0.367, 0.571] |
| shorter is buggy | 0.756 | 0.500 | 1.000 | 0.000 | 0.500 |
| length | 0.244 | 0.500 | 0.000 | 1.000 | 0.500 |

**All 16 fine-tuned models pass bar 1 here; TF-IDF does not.**
- On PrimeVul test only 8 of the 16 passed, so its CIs hid real signal.
  - enc-pv and the seed-42 control, which failed there at 0.51, score 0.58 here.
- **Every fine-tuned model tells buggy from fixed better than chance,** with length taken out,
  on code with no CVE, commit or function shared with its training data.
- **The signal is small and flat:**
  - 15 of 16 models sit between 0.555 and 0.609, and two Qwen runs lead (qwen-pv and the Juliet
    shortcut control);
  - raw pair accuracy is 0.55–0.64, against 0.76 for "shorter is buggy";
  - most of the spread on PrimeVul test (0.51–0.66) was noise.
- **The models that leaned on inverse length fall back here:**
  - enc-sig-all scores 0.369 on buggy-longer pairs;
  - enc-sig-matched scores 0.482.
  These were the pre-registered pick and the most consistent buggy-vs-fixed signal in
  [`signal.md`](signal.md). Both are now the two lowest models.

## Question 2: does mixed-negatives' gain replicate?

Pooled over seeds 42 and 43, mixed minus control, with the same pairing as
[`mixed.md`](mixed.md) ([`runs/secvul/`](runs/secvul/)):

| | Δ balanced [95% CI] | Δ AUC on the benchmark [95% CI] |
|---|---|---|
| **pooled** | **+0.000 [−0.018, +0.018]** | +0.009 [+0.002, +0.017] |
| seed 42 | +0.002 [−0.021, +0.024] | +0.010 [+0.001, +0.019] |
| seed 43 | −0.002 [−0.027, +0.025] | +0.009 [−0.001, +0.019] |

**No.** The PrimeVul gain (+0.070 [+0.003, +0.143]) does not replicate: on 25 times as many
buggy-longer pairs the effect is zero, with a CI of ±0.018.
- This fits the post-hoc reading in `mixed.md`: the PrimeVul gain came from a weak seed-42
  control, and that control (0.581) matches the mixed runs here.
- The AUC here ranks every benchmark function, buggy against fixed. Half the rows are buggy,
  and they are not the PrimeVul population, so this is not the AUC that mixed lost on PrimeVul.

## Question 3: does the order of models agree with PrimeVul test?

Spearman over the 16 fine-tuned models, balanced accuracy on PrimeVul test against this
benchmark: **ρ = +0.25, 95% CI over models [−0.37, +0.81]** (reported only).

**The two benchmarks barely agree on which model is best.**
- PrimeVul's top two (the Juliet shortcut control, enc-sig-matched) end up first and next to
  last here.
- With CIs of about ±0.10 on PrimeVul against about ±0.02 here, low agreement is what noise in
  PrimeVul would produce.
- **For comparing models on buggy-vs-fixed, this benchmark should be the reference from now
  on.**

## Also reported (not pre-registered as questions)

### Seen and unseen projects; bug classes

Length-balanced pair accuracy for selected models
([`secvul_subsets.json`](secvul_subsets.json), [`secvul_subsets.py`](../scripts/secvul_subsets.py)).
The class columns are small, so read them as directions:

| model | seen projects (2,101) | **unseen projects (539)** | oob (1,327) | null (466) | uaf (393) | int (370) | double free (84) |
|---|---|---|---|---|---|---|---|
| qwen-pv | 0.592 | **0.634 [0.573, 0.692]** | 0.613 | 0.569 | 0.517 | 0.670 | 0.623 |
| qwen-pv-juliet-shortcut | 0.601 | **0.628 [0.569, 0.690]** | 0.591 | 0.608 | 0.559 | 0.714 | 0.699 |
| qwen-pv-juliet | 0.569 | 0.594 [0.536, 0.648] | 0.558 | 0.551 | 0.596 | 0.702 | 0.570 |
| enc-pv | 0.585 | 0.586 [0.524, 0.641] | 0.583 | 0.608 | 0.536 | 0.596 | 0.630 |
| enc-bal-ctrl-s43 | 0.594 | 0.510 [0.452, 0.568] | 0.581 | 0.589 | 0.548 | 0.558 | 0.702 |
| enc-sig-lines | 0.591 | 0.427 [0.367, 0.486] | 0.573 | 0.634 | 0.548 | 0.422 | 0.647 |
| tfidf | 0.542 | **0.352 [0.295, 0.408]** | 0.549 | 0.492 | 0.469 | 0.413 | 0.530 |

- **On unseen projects the Qwen runs hold up, and the encoders are mixed.**
  - All three Qwen runs pass bar 1 there.
  - Only 4 of the 13 encoders do (enc-pv, enc-pv-juliet, the seed-42 control, enc-mix-s43).
  - The Qwen edge over enc-pv is not significant overall (below).
- **TF-IDF is reliably *inverted* on unseen projects (0.35).** It learned which project's code
  looks vulnerable, not what a bug looks like. On a new project, what it carries over points
  the wrong way.
- **Use-after-free is the weakest class.** Most models sit at 0.52–0.59 on it. That is
  plausible, since the bug is about object lifetime across calls, and one function shows little
  of that.

### Extra paired comparisons (post hoc, 5 tests; read with that in mind)

| B vs A | Δ balanced [95% CI] | Δ raw pair acc [95% CI] |
|---|---|---|
| qwen-pv vs enc-pv | +0.017 [−0.011, +0.046] | +0.030 [+0.007, +0.054] |
| qwen-pv vs tfidf | +0.091 [+0.060, +0.122] | +0.150 [+0.125, +0.176] |
| enc-pv vs tfidf | +0.074 [+0.043, +0.104] | +0.120 [+0.094, +0.145] |
| qwen-pv-juliet vs qwen-pv | −0.023 [−0.051, +0.005] | −0.011 [−0.033, +0.011] |
| Juliet shortcut control vs qwen-pv-juliet | +0.031 [+0.002, +0.060] | +0.026 [+0.005, +0.047] |

- **Qwen vs the encoder:** still not resolved on the balanced metric, even with 25× the
  pairs. Qwen's raw pair edge is partly length.
- **Both beat TF-IDF clearly** on buggy-vs-fixed.
- **Juliet** still doesn't help on real code.
- **The shortcut control edges the clean Juliet run** (CI barely excludes 0, one of five
  post-hoc tests). The plan said to check whether Juliet's giveaway names (`bad`, `good`, …)
  appear in real code, so I checked:
  - only 24 of 2,640 pairs differ in them at all;
  - in 17 of those, `bad` appears more often on the *fixed* side, which would hurt the shortcut
    model.
  So the giveaways do not explain it. Each Qwen setting has one seed, and encoder seeds differ
  by about this much, so this is most likely run-to-run noise.

## What changes

- **Bar 1 is met by every fine-tuned model on independent data.** The models learned a real,
  small buggy-vs-fixed signal: about 0.58–0.61 length-balanced, beyond length.
- **None of the training-signal changes** (matched or mixed negatives, renaming, the line
  loss) improves it. The ones that looked best on PrimeVul were leaning on inverse length.
- **Qwen is the better bet for code from new projects** (0.59–0.63 vs 0.43–0.59 for the
  encoders).
  This is a subset result, not a pre-registered test.
- **Model comparisons on buggy-vs-fixed should use this benchmark from now on,** not PrimeVul
  test's 240 pairs.
