# Training-signal experiments on UniXcoder (Kaggle job `memsafe-encoder-signal`)

**Question.** Seven runs on four base models (125M–600M) all land at 0.56–0.66 test pair
accuracy ([`qwen.md`](qwen.md)). Size and base don't move it, so the next lever is the training
signal. Three changes were tried, each alone and all together, on the cheapest model (UniXcoder):

| run | adds (trainer flag) | what it is meant to fix |
|---|---|---|
| `enc-sig-ctrl` | nothing: `enc-pv` again with seed 43 | measures run-to-run noise |
| `enc-sig-matched` | `--neg-sampling matched` | random negatives are ~4.7× shorter than vulnerable functions, so they teach length. Matched negatives come from the same project, drawn from the 32 nearest by log length |
| `enc-sig-rename` | `--rename-ids 0.5` | half the training units get identifiers renamed consistently ([`c_rename.py`](../scripts/c_rename.py)), so names (repeat offenders) carry less signal |
| `enc-sig-lines` | `--line-loss 0.5` | a token head learns which tokens the fix changed (BCE on the buggy side of each pair), so the model is told *where* the bug is |
| `enc-sig-all` | all three | |

**Settings.** Same as `enc-pv`: PrimeVul only, 3 epochs, max-len 1024, lr 2e-5. Every run keeps
the epoch with the best **validation pair accuracy** (`--select pair`; AUC only breaks ties).
- Trainer: [`train_qwen.py`](../scripts/train_qwen.py) (via `train_encoder.py`).
- With default flags its output is unchanged from earlier runs (checked with CPU smoke runs).
- Notebook pinned to commit `01dbeeb`.
- Files: `runs/enc-sig-*/` (metrics, train log), `scores/enc-sig-*`, and every paired test in
  [`runs/signal-job/`](runs/signal-job/).

**Pre-registered decision.**
- The winner is the run with the highest validation pair accuracy among the four
  interventions.
- An intervention "helps" only if its paired test Δpair vs `enc-pv` excludes 0. The ctrl run
  shows how big seed noise is.

## Validation (picks the epoch and the winner)

| run | kept epoch | val AUC | **val pair acc** | other epochs (pair acc) | train min |
|---|---|---|---|---|---|
| enc-pv (seed 42) | 3 | 0.738 | 0.652 | 0.455, 0.626 | 28 |
| enc-sig-ctrl (seed 43) | 3 | 0.768 | 0.662 | 0.470, 0.626 | 31 |
| enc-sig-matched | 2 | 0.533 | 0.705 | 0.699, 0.688 | 51 |
| enc-sig-rename | 2 | 0.731 | 0.647 | 0.548, 0.612 | 32 |
| enc-sig-lines | 3 | 0.770 | 0.634 | 0.422, 0.582 | 29 |
| **enc-sig-all** (pick) | 1 | 0.280 | **0.723** | 0.669, 0.662 | 88 |

- Matched negatives cost about 1.7× the training time: there are more steps per epoch (432 vs 242),
  because matched negatives are as long as the positives.
- In the `all` run, 93.2% of matched negatives came from the same project; the median length
  ratio to their positive was 1.00.
- The line loss fell 1.36 → 1.25 → 1.08 over the epochs (chance ≈ 1.35). The head learns
  something on train; there is no held-out check of it yet.

## Test

| run | AUC | AP | pair acc | recall @ 5% | AUC, shortest quartile | unseen-project AUC | type macro-F1 |
|---|---|---|---|---|---|---|---|
| TF-IDF | 0.838 | 0.131 | 0.485 [0.421, 0.546] | 0.374 | 0.512 | 0.794 | 0.423 |
| length | 0.810 | 0.068 | 0.121 | 0.316 | 0.609 | 0.827 | – |
| enc-pv (seed 42) | 0.781 | 0.058 | 0.598 [0.540, 0.656] | 0.287 | 0.642 | 0.778 | 0.238 |
| enc-sig-ctrl (seed 43) | 0.823 | 0.064 | 0.590 [0.533, 0.646] | 0.313 | 0.733 | 0.811 | 0.244 |
| enc-sig-matched | 0.563 | 0.019 | 0.662 [0.606, 0.719] | 0.103 | 0.426 | 0.541 | 0.209 |
| enc-sig-rename | 0.774 | 0.055 | 0.590 [0.533, 0.646] | 0.284 | 0.640 | 0.774 | 0.223 |
| enc-sig-lines | 0.815 | 0.059 | 0.575 [0.519, 0.629] | 0.316 | 0.677 | 0.804 | 0.229 |
| **enc-sig-all** (pick) | 0.237 | 0.008 | **0.704** [0.650, 0.760] | 0.003 | 0.395 | 0.221 | 0.151 |

### Paired tests (B − A, 95% CI; 2,000 bootstrap resamples)

| B vs A | ΔAUC | ΔAP | Δpair acc | Δlength-balanced pair acc¹ |
|---|---|---|---|---|
| **ctrl vs enc-pv** (same settings, new seed) | **+0.042** [+0.028, +0.057] | +0.007 n.s. | −0.008 [−0.063, +0.048] | +0.124 [−0.004, +0.243] |
| matched vs enc-pv | **−0.218** | **−0.039** | **+0.065** [+0.002, +0.125] | **+0.148** [+0.044, +0.255] |
| rename vs enc-pv | −0.007 n.s. | −0.002 n.s. | −0.008 [−0.071, +0.056] | +0.023 n.s. |
| lines vs enc-pv | **+0.034** | +0.002 n.s. | −0.023 [−0.083, +0.033] | +0.000 n.s. |
| all vs enc-pv | **−0.545** | **−0.050** | **+0.106** [+0.040, +0.175] | +0.055 [−0.064, +0.167] |
| matched vs ctrl | **−0.260** | **−0.045** | **+0.073** [+0.006, +0.138] | +0.024 [−0.084, +0.136] |
| rename vs ctrl | **−0.049** | −0.009 n.s. | +0.000 n.s. | −0.101 [−0.224, +0.020] |
| lines vs ctrl | −0.008 n.s. | −0.005 n.s. | −0.015 n.s. | −0.124 [−0.262, +0.017] |
| all vs ctrl | **−0.586** | **−0.057** | **+0.115** [+0.046, +0.185] | −0.069 [−0.197, +0.064] |
| all vs matched | **−0.326** | **−0.012** | +0.042 [−0.027, +0.113] | −0.093 [−0.202, +0.010] |
| matched vs TF-IDF | **−0.275** | **−0.112** | **+0.177** [+0.098, +0.258] | **+0.191** [+0.041, +0.331] |
| qwen-pv vs ctrl | +0.002 [−0.015, +0.019] | −0.008 n.s. | +0.052 [−0.017, +0.119] | +0.010 [−0.111, +0.137] |
| qwen-pv vs matched | **+0.261** | **+0.037** | −0.021 n.s. | −0.015 n.s. |

Bold = the CI excludes 0. ¹ Added after the test numbers were seen (see below); post hoc.

**By the pre-registered rule, `all` wins and both `matched` and `all` "help".** The rest of
this report explains why that reading doesn't hold up.

## Finding 1: seed noise is as large as the effects we have been reporting

`enc-sig-ctrl` is `enc-pv` with only the seed changed. Its test AUC is **+0.042 higher, and the
paired test calls that significant**. The paired bootstrap covers test-set noise only, not
training noise. So:
- Qwen's "significant" AUC gain over the encoder (+0.043, [`qwen.md`](qwen.md)) is the size of
  one reseed. Against the seed-43 control, **qwen-pv shows no difference on anything**:
  ΔAUC +0.002, ΔAP −0.008, Δpair +0.052 (all n.s.).
- `lines`' +0.034 AUC over enc-pv is noise too: against ctrl it is −0.008.
- Any single-seed comparison between two trained models in these reports is good to about
  ±0.04 AUC. Treat earlier "B better" AUC verdicts between fine-tuned models as unresolved.

## Finding 2: raw pair accuracy rewards an inverse-length shortcut (post hoc)

A fix usually *adds* code (a bounds check, a NULL test). So the buggy side is the **shorter**
one in 206 of 240 test pairs (86%; valid 220 of 269, 82%).
- The rule "shorter is buggy" scores raw pair accuracy **0.879** on test (0.842 on valid). That
  beats every model.
- `baselines.md` and `metrics.py` said pair accuracy is the one metric length cannot inflate.
  That holds only for "longer is buggy" (0.121). The pair loss, which pushes the buggy side
  above its own (longer) fix, rewards the inverse rule directly.
- `enc-sig-all`'s score has a Spearman correlation of **−0.93** with length (matched: −0.31;
  every other model +0.6 to +0.8). It became an inverse-length detector: it gets 73% of
  buggy-shorter pairs right and 40% of buggy-longer ones.

**Length-balanced pair accuracy** (new in `metrics.py`, [`length_balanced_pairs.py`](../scripts/length_balanced_pairs.py)):
the mean of pair accuracy over the buggy-shorter pairs and over the buggy-longer pairs.
- Pairs of equal length (10 on test) are left out.
- Both length rules and a coin score exactly 0.5.
- Test has only **24** buggy-longer pairs (valid 36), so its CIs are wide (±0.10).

| model | test raw | **test balanced** [95% CI] | test acc: buggy shorter / longer | valid raw | valid balanced [95% CI] |
|---|---|---|---|---|---|
| shorter-is-buggy | 0.879 | **0.500** | 1.000 / 0.000 | 0.842 | 0.500 |
| length | 0.121 | **0.500** | 0.000 / 1.000 | 0.158 | 0.500 |
| TF-IDF | 0.485 | **0.466** [0.367, 0.571] | 0.473 / 0.458 | 0.535 | 0.501 [0.415, 0.585] |
| enc-pv | 0.598 | **0.509** [0.414, 0.609] | 0.621 / 0.396 | 0.652 | 0.613 [0.531, 0.695] |
| enc-pv-juliet | 0.596 | **0.585** [0.484, 0.681] | 0.587 / 0.583 | 0.662 | 0.669 [0.586, 0.745] |
| enc-mbert-pv | 0.562 | **0.601** [0.506, 0.694] | 0.556 / 0.646 | 0.675 | 0.647 [0.560, 0.728] |
| enc-ettin-pv | 0.596 | **0.565** [0.464, 0.666] | 0.609 / 0.521 | 0.693 | 0.665 [0.582, 0.744] |
| enc-sig-ctrl | 0.590 | **0.633** [0.533, 0.724] | 0.578 / 0.688 | 0.662 | 0.613 [0.528, 0.697] |
| enc-sig-matched | 0.662 | **0.657** [0.563, 0.747] | 0.667 / 0.646 | 0.705 | 0.671 [0.589, 0.749] |
| enc-sig-rename | 0.590 | **0.531** [0.433, 0.626] | 0.604 / 0.458 | 0.647 | 0.618 [0.528, 0.702] |
| enc-sig-lines | 0.575 | **0.509** [0.405, 0.607] | 0.580 / 0.438 | 0.634 | 0.634 [0.550, 0.719] |
| enc-sig-all | 0.704 | **0.563** [0.467, 0.658] | 0.731 / 0.396 | 0.723 | 0.620 [0.539, 0.705] |
| qwen-pv | 0.642 | **0.642** [0.543, 0.740] | 0.638 / 0.646 | 0.675 | 0.613 [0.523, 0.695] |
| qwen-pv-juliet | 0.627 | **0.572** [0.468, 0.681] | 0.643 / 0.500 | 0.727 | 0.633 [0.546, 0.720] |
| qwen-pv-juliet-shortcut | 0.656 | **0.662** [0.553, 0.753] | 0.658 / 0.667 | 0.753 | 0.730 [0.645, 0.806] |

What this says:
- **There is real signal beyond length.** On validation, every fine-tuned model's balanced CI
  is above 0.5. TF-IDF's is not.
- **On test, nothing can be ranked.** Two seeds of the same model score 0.509 and 0.633.
  With 24 buggy-longer pairs, one pair moves the balanced score by 0.02.
- **`all`'s pair "win" is mostly the shortcut**: 0.704 raw, 0.563 balanced, and against ctrl
  its balanced Δ is −0.069 (n.s.).
- **`matched` is the most consistent model**: about the same on both length groups, and the
  highest balanced score among PrimeVul-only encoders on both valid (0.671) and test (0.657).
  But against ctrl its balanced Δ is only +0.024 [−0.084, +0.136]. Its significant gain over
  enc-pv mostly reflects enc-pv being a weak seed on this metric.

## Finding 3: matched negatives break population ranking (post hoc)

Matched negatives take length and project out of the training contrast. The model then has no
reason to score long functions above short ones. But the test population is ranked mostly by
length (length alone has AUC 0.81). So `matched` falls to AUC 0.563 and `all` to 0.237: it
ranks *inversely* to length.

A narrower check: AUC within strata of the same project and the same length decile
([`stratified_auc.py`](../scripts/stratified_auc.py); `stratified_auc_{test,valid}.json`).
In these strata length is nearly useless (0.560 on test).

| model | test stratified AUC [95% CI] | valid | Spearman(score, length), test |
|---|---|---|---|
| length | 0.560 [0.512, 0.596] | 0.529 | +1.00 |
| TF-IDF | 0.658 [0.610, 0.704] | 0.640 | +0.62 |
| enc-pv | 0.602 [0.546, 0.670] | 0.574 | +0.64 |
| enc-sig-ctrl | 0.639 [0.592, 0.693] | 0.620 | +0.73 |
| enc-sig-matched | 0.589 [0.523, 0.659] | 0.571 | −0.31 |
| enc-sig-rename | 0.601 [0.532, 0.677] | 0.545 | +0.63 |
| enc-sig-lines | 0.604 [0.563, 0.659] | 0.621 | +0.73 |
| enc-sig-all | 0.541 [0.492, 0.583] | 0.529 | −0.93 |
| qwen-pv | 0.661 [0.606, 0.730] | 0.658 | +0.62 |

- Even with length and project held fixed, matched negatives do **not** rank better than the
  random-negative runs. They lose the length cue without gaining a within-stratum one.
- TF-IDF ties the best fine-tuned models here (0.658 vs qwen-pv 0.661). Within a project, the
  names and tokens TF-IDF sees work as well as anything the models learned.

## Finding 4: renaming and the line loss don't help

- **Renaming** costs AUC (−0.049 vs ctrl). Pair accuracy is unchanged, and balanced pair
  accuracy is lower (n.s.).
  - Its reliance on repeat offenders barely moves. 8 of its 24 top-1% test hits are
    repeat offenders, against 11 of 26 for ctrl. AP without repeat offenders is 0.041 against
    0.049 ([`repeat_offenders.py`](../scripts/repeat_offenders.py)).
  - Within-stratum AUC is also no better.
- **The line loss** changes nothing measurable on the classification score: every Δ vs ctrl is
  n.s., and balanced pair accuracy is lower (n.s.). Whether its token head finds the changed
  lines on held-out pairs (Phase 6) is untested; that needs the model files from Kaggle.

## Verdict

1. **No intervention is a demonstrated improvement.** The pre-registered rule picks `all`, and
   its raw pair gain is significant. But it is mostly an inverse-length shortcut, it ranks
   functions worse than chance (AUC 0.24), and against the reseeded control its length-balanced
   pair accuracy is no better.
2. **Matched negatives are the one change worth keeping in view.**
   - They give the most consistent buggy-vs-fixed signal (balanced 0.67 valid, 0.66 test, same
     in both length groups).
   - But they destroy population ranking, and against ctrl the balanced gain is not resolved.
   - On their own, they are a pair re-ranker, not a scanner.
3. **Single-seed comparisons of fine-tuned models are unreliable at ±0.04 AUC.** Qwen's AUC
   advantage over the encoder falls inside that, and Qwen ties the seed-43 encoder everywhere.
4. **Raw pair accuracy should not be the selection metric or the bar.** It is shortcut-prone in
   the same direction the pair loss pushes. Validation and test have too few buggy-longer
   pairs (36 and 24) to make the balanced version precise.
5. Under the balanced metric, bar 1 (pair CI above 0.5 on test) still holds for qwen-pv,
   qwen-pv-juliet-shortcut, enc-sig-matched, enc-sig-ctrl and enc-mbert-pv (lower bounds
   0.506–0.563). It no longer holds for enc-pv, enc-pv-juliet, enc-ettin-pv, qwen-pv-juliet or
   the other signal runs, whose CIs include 0.5.

## Next (proposals; nothing launched)

These were all decided after seeing the test numbers, so they are post hoc.
- **Switch selection and bar 1 to length-balanced pair accuracy**, and report raw pair
  accuracy only next to it. (The user's decision.)
- **More pairs for a precise metric:** valid and test hold 269 and 240 pairs. Re-splitting is
  not an option, but a second paired benchmark (CVEfixes/MegaVul memory-CWE pairs from projects
  outside PrimeVul's splits) could add buggy-longer pairs.
- **Mixed negatives** (half matched, half random) on UniXcoder, about 40 GPU-minutes: keep
  population ranking and gain the within-pair signal.
- **Two-stage scoring** (CPU only): rank with a random-negative model or TF-IDF, then re-rank
  within the top slice with the matched model.
- **Seeds:** any intervention worth claiming needs ≥ 2 seeds per arm before a paired test is
  believed.
- **Held-out line-hit check** for the `lines` token head: Top-1/Top-5 changed-line hit rate on
  valid pairs, CPU only, once its model files are downloaded.
