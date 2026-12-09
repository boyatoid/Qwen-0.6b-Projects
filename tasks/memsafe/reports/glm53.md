# GLM 5.3 on the SecVulEval pair benchmark: is it a better teacher than our models?

This was the pre-registered next step after the mutation job ([`mutation_job.md`](mutation_job.md)).
Distillation is only worth its cost if the teacher is clearly better than our own models.
The rule, the budget, and one amendment were committed before any GLM accuracy was read
(`e2d269f`, `468bcd3`).

## Setup

- **Runner:** `scripts/llm_bench.py`, through NanoGPT, using `z-ai/glm-5.3` (GLM 5.3 at its
  low reasoning tier).
- **One call per function.** GLM sees one function at a time and never both sides of a pair,
  exactly as our models score them.
- **Prompt:** version `v1`, temperature 0. It asks for JSON `{p_vuln, bug_type}`.
- **Coverage:** all 2,640 pairs (5,280 functions). Every response is cached under
  `data/teacher_cache/` (git-ignored), so the scores can be rebuilt for free.
- **Not tested:** high reasoning (`z-ai/glm-5.3:thinking`). Its pilot was cut off on 63 of
  100 calls, because an 8k-token cap overrode the intended 16k. Even with the 8k cap, a full run
  was projected at $37.50, over this part's $25.32 budget. The user chose low reasoning only.

## Cost and reliability

| | low tier, full run | pilot, low | pilot, high (unusable) |
|---|---|---|---|
| functions | 5,280 (100 from the pilot cache) | 100 | 100 |
| billed (NanoGPT) | **$3.33** | $0.08 | $0.71 |
| output tokens / function | 107 | 103 | 5,821 (63 cut off at 8k) |
| errors / unparseable answers | 0 / 12 (0.2%) | 0 / 0 | 0 / 63 |
| wall time | 36 min (8 parallel calls) | 1 min | 30 min |

**Total spent: about $4.12 of $25.32.**

## Primary result: GLM 5.3 (low) is not a better teacher

Length-balanced pair accuracy on all 2,640 pairs:

| model | balanced | 95% CI | buggy shorter | buggy longer | ties |
|---|---|---|---|---|---|
| `qwen-pv` (Qwen3-0.6B) | 0.601 | [0.578, 0.624] | 0.645 | 0.556 | 1% |
| `enc-mut-cur-s42` (best encoder) | 0.596 | [0.575, 0.618] | 0.580 | 0.613 | 5% |
| `tfidf-mut` | 0.588 | [0.566, 0.611] | 0.621 | 0.555 | 4% |
| `enc-bal-ctrl-s42` | 0.581 | [0.558, 0.603] | 0.600 | 0.562 | 5% |
| **`glm53-low`** | **0.558** | **[0.540, 0.577]** | 0.560 | 0.556 | **36%** |
| `tfidf` (PrimeVul) | 0.510 | | | | |

**By the rule, distillation is not worth pursuing.** It needed GLM's lower CI bound to be
above the best encoder's 0.596; the bound is 0.540.

Paired tests on the same pairs, GLM minus each model:

| vs | Δ balanced | Δ AUC (5,280 functions) | Δ AP |
|---|---|---|---|
| `enc-mut-cur-s42` | **−0.038 [−0.066, −0.011]** | +0.030 [+0.012, +0.047] | +0.031 [+0.014, +0.047] |
| `qwen-pv` | **−0.043 [−0.070, −0.015]** | +0.030 [+0.011, +0.050] | +0.025 [+0.007, +0.043] |
| `enc-bal-ctrl-s42` / `s43` | −0.023 / −0.020 (both CIs include 0) | +0.034 / +0.035 | +0.035 / +0.034 |
| `tfidf-mut` | −0.030 [−0.058, −0.002] | +0.028 [+0.006, +0.051] | +0.027 [+0.008, +0.047] |
| `tfidf` | +0.048 [+0.021, +0.076] | +0.053 | +0.047 |

## Secondary results (reported, no decision)

- **GLM is less fooled by length and project, but it can't tell a bug from its fix.**
  - **Across all 5,280 functions**, GLM ranks a little better than every fine-tuned model:
    AUC 0.547 against 0.513–0.518. Every model is near 0.5 here, because each buggy function's
    fix sits right next to it in the set.
  - **Within a pair**, though, GLM gives both versions the same score 36% of the time. It
    uses only 21 distinct probabilities, mostly 0.1, 0.0 and 0.05.
  - **Flag rate:** it flags (p ≥ 0.5) 34% of the vulnerable functions and 26% of the fixed
    ones.
- **Bug type:** GLM names some bug class for 1,012 of the 2,640 vulnerable functions. For
  those, the class is right 59% of the time.
  - oob is right in 411 of 575 cases; null_deref in 128 of 193.
  - It often reads int_overflow as oob (73 of 123).
  - It rarely names double_free; uaf is right in 31 of 102.

**Subsets** (balanced):

| subset | `glm53-low` | `enc-mut-cur-s42` | `qwen-pv` |
|---|---|---|---|
| CVEs 2023–2024 | 0.531 [0.502, 0.559] | 0.593 | 0.620 |
| projects not in PrimeVul train | 0.542 [0.492, 0.590] | 0.522 | 0.634 |
| pairs from 1-function commits | **0.610** [0.570, 0.649] | 0.620 | 0.587 |

- **GLM's best slice is the cleanest-label pairs**, where it draws level with the encoders.
- **Its weakest slice is the newest CVEs.** GLM may have seen older CVE fixes during
  pretraining, which would push its overall score *up*. So the verdict that GLM is not a better
  teacher doesn't depend on whether it was exposed to older fixes.

## Caveats

- **Only the low tier was measured.** High reasoning might do better, and is untested here.
  The pilot found that high reasoning uses over 8k tokens per function, so a fair test needs a
  higher cap and more than $38 for the whole benchmark.
- **One prompt, zero-shot, pointwise.** A prompt with examples, or one that shows both
  versions, would score differently. Showing both versions would answer a different question
  (spotting the fix), which our models never get to do.
- **Routing:** NanoGPT spreads GLM requests over many hosts. Every response reports
  `z-ai/glm-5.3`, but the host and its quantisation aren't recorded.

## What follows

- **No distillation from GLM 5.3 at low reasoning.** On this benchmark it is a worse pair
  judge than our 125M encoder and our 0.6B Qwen, which run locally at no API cost.
- **Its one edge is ranking across functions** (AUC +0.03), together with naming the right
  bug class when it does flag something. That could make it useful later as a second opinion
  on the top flagged functions (the harness idea), but not as a teacher.
- Of the $25.32 budget, about $21.20 is unspent.
- The open levers are:
  - the CPU score combination (`tfidf-mut` + encoder);
  - fixing the synthetic stage (one synthetic epoch, mixed with real pairs, new mutators);
  - a high-reasoning test, which is over this part's budget.

## Files

- `reports/scores/glm53-low_secvul.npy` (P(vulnerable) per benchmark row) and
  `glm53-low_secvul.summary.json`
- `reports/runs/glm/`: paired tests against each model, bug-type confusion, the run log, and
  the fixed-0.5 threshold file used only by McNemar
- `reports/runs/glm-pilot/`: pilot logs and summaries (the high tier's accuracy removed, per
  the amendment)
- `reports/length_balanced_secvul.json` and `reports/secvul_subsets.json` (`glm53-low`
  added; every other value unchanged)
