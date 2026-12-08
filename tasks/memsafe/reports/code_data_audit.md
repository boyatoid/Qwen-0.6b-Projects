# Phase 1b: PrimeVul + Juliet audit

Reproduce: `python3 tasks/memsafe/scripts/audit_code_data.py --data <dir> --download`
(~75 s after a ~1 GB download). Every number below is in
[`code_data_audit.json`](code_data_audit.json). Audited 2026-12-07.

**Verdict: both datasets are usable, with conditions. Two popular mirrors must not be used.**

| Source | Role | Verdict |
|---|---|---|
| `Andrefty/PrimeVul-v0.1-hf` | Real-code train / val / **test** | ✅ Use, after the fixes below |
| `ASSERT-KTH/PrimeVul` | — | ⛔ **Labels inverted.** Do not use. |
| `LorenzH/juliet_test_suite_c_1_3` | — | ⛔ **Good versions lost their functions** (96% of single-file memory cases). Replaced by the NIST original. |
| NIST SARD Juliet C/C++ 1.3 zip (sha256 `ada9d7e1…`, matches NIST's published hash) | Synthetic **training only** | ✅ Use, after scrubbing and dropping undecidable functions ([Phase 2](data_splits.md)) |
| `Vyber07/cyber-security` | — | ⛔ No labels ([separate report](vyber07_audit.md)) |

---

## 1. A popular PrimeVul mirror has every label inverted

`ASSERT-KTH/PrimeVul` (~6.4k downloads) labels **97% of functions vulnerable**. PrimeVul is
~3% vulnerable.

On the **82,013** training functions it shares with v0.1, the function text is
**identical in all 82,013** cases, and the label **agrees in 0**. Valid (0/378), test (0/510)
and the paired training split (0/4,066) show the same thing. The `is_vulnerable` column is
negated. This is consistent with both the authors' published counts (~7k vulnerable / ~229k
benign) and the CVE metadata in v0.1.

A model trained on that mirror learns the opposite task. If it's evaluated on the same mirror,
it will look perfectly fine: the error is only visible against another source. This is the
`ram` lesson from Spam-Or-Ham again, larger and more dangerous. **The `verify_splits.py` port
must check the vulnerable rate (2–4%) so an inverted copy can never get in.**

## 2. Length is a shortcut, and pairs expose it

| Test | Result |
|---|---|
| AUC of **raw character length** as the vulnerability score (unpaired test) | **0.824** |
| Median Qwen3 tokens: all functions vs **vulnerable** functions | 140 vs **628** |
| Test pairs where the vulnerable version is the longer one | **47 / 435 (10.8%)**, 14 ties |

Vulnerable functions are long, because big parsers and decoders are where CVEs happen. A
model that only counts characters would post a respectable AUC on the standard unpaired
metric. Inside a vulnerable/patched pair, length points the **wrong** way: fixes add checks,
so the patched version is longer 86% of the time. A length-learner will therefore do *worse
than chance* on pairs.

**Decisions:**
- **Pair-wise accuracy is a primary metric**, not a secondary one. It's the only metric here
  that length can't inflate.
  - *Correction (Dec 8):* "longer is buggy" can't inflate it, but the inverse rule ("shorter
    is buggy") scores 0.879. See `signal.md` and the length-balanced pair accuracy in
    `metrics.py`.
- Report a **length-only baseline** next to TF-IDF and cppcheck. Every model must beat it on
  *both* unpaired AUC and pairs.
- Report unpaired metrics **within length bands** (e.g. quartiles), so a model's score can't
  come from length.
- Train on pairs as well as unpaired data. A pair is a contrast in which length is not a usable signal.

## 3. Truncation would cut off most vulnerable code

| Qwen3 tokens | ≤512 | ≤1024 | ≤2048 |
|---|---|---|---|
| All functions | 84% | 93% | 97% |
| **Vulnerable functions** | **44%** | **65%** | **82%** |

At 512 tokens, 56% of vulnerable functions lose their tail, and the bug can be in it.
**Decision:** `max_len` = 2048 for Qwen, plus **sliding windows with max-pooling** for longer
functions, for every model. The encoder (512 tokens) relies entirely on the windows.
Report results by length band so truncation effects show up.

## 4. Class coverage: half of PrimeVul's vulnerabilities aren't memory bugs

Vulnerable functions by memsafe class:

| Split | oob | null_deref | int_overflow | uaf | double_free | **other** |
|---|---|---|---|---|---|---|
| train | 1,591 | 272 | 357 | 228 | **75** | 2,339 |
| valid | 211 | 54 | 35 | 28 | **8** | 257 |
| test | 187 | 47 | 26 | 39 | **12** | 238 |
| test pairs | 145 | 39 | 19 | 29 | **10** | 193 |

- **"Other" vulnerable ≠ safe.** The top "other" CWEs are 20 (input validation), 200 (info
  leak), 703, 399, 264, 369 (divide by zero), 401 (leak), 362 (race). These functions are
  **excluded** from memsafe training. They must never be negatives. `classes.py` returns
  `other` for them so this can't happen by accident.
- **Some "other" rows are memory bugs under a vague CWE.** Of the "other" CVE descriptions,
  396 clearly name a memsafe class (e.g. CWE-20 described as "out-of-bounds read").
  Relabelling these is a Phase 2 *option*, and only for train; test labels stay as published.
- **double_free has 12 test functions.** Any per-class number for it will have a CI wider than
  the number. Report macro-F1 with that caveat, plus a merged `uaf + double_free` "lifetime"
  view. Juliet supplies most of the double_free training signal.

## 5. PrimeVul is otherwise in good shape

- **Duplicates / conflicts** (comments and whitespace stripped): train 599 duplicate rows, 50
  texts labeled both ways; test 7 and 2.
- **Leakage:** 30 texts shared train→test (1 vulnerable), 128 train→valid, 12 valid→test.
  Removed in Phase 2. This is small, but in a test set with 549 vulnerable functions, every
  leaked one counts.
- **The split is by time, not by project.** The median CVE year is 2017 for train and 2021 for
  test, but **146 of 220 test projects also appear in train**. Decision: keep the official
  split, so results are comparable with published work, and **also report an unseen-project
  subset**: 4,635 test functions, 70 vulnerable, 68 pairs. It's small, so its CIs will be wide;
  say so.
- **Pairs are intact:** test 433/435, train 3,772/3,789 consecutive rows form a
  vulnerable/patched pair on the same commit.
- **Label plausibility:** for 2,781 vulnerable functions whose CVE text names a function, the
  labeled function **is** the named one in **2,104 (76%)**. The rest are mostly the caller,
  or wherever the fix landed. Treat ~24% as an upper bound on noise for the reading "the bug
  is *in* this function". CWE-derived classes agree with the CVE text in 76–90% of rows,
  depending on class (keyword check).
- **Whole-file context** (`file_info.json`) exists for 69% of train, 76% of test and 81% of
  test pairs. That's enough for the Phase 5b caller-lift files.

## 6. Juliet: the shortcuts are everywhere, and many labels can't be learned from the code

> **Correction (Phase 2).** This section audited the `LorenzH` mirror. Extracting functions
> for Phase 2 showed that the mirror's **good** text contains **no function at all in 96% of
> single-file memory test cases** (17,476 of 18,175). `goodG2B()`, `goodB2G()` and `good()`
> were lost when the mirror was built; only the header and `main` survive. That makes the
> mirror unusable for safe examples, and it distorts the "identical after scrubbing" figure
> below, because a near-empty good file rarely matches its bad twin.
>
> Phase 2 therefore uses the **NIST original** (sha256 matches the value NIST publishes). It
> labels functions by the `#ifndef OMITBAD` / `#ifndef OMITGOOD` block they sit in, and
> measures undecidability **per function**: **33,142 of 155,955 extracted functions (21%)**
> are identical to a twin with the opposite label after scrubbing, and are dropped. The
> shortcut findings below (CWE in the header, `bad`/`good` names) hold for the original too.
> Phase 2 also found three subtler giveaways the scrubbing has to remove: numbered good
> variants (`goodG2B1`/`good2` vs a single `bad`), `static` on good helpers only, and the
> `"Benign, fixed string"` literal. See [data_splits.md](data_splits.md).


| Check | Result |
|---|---|
| Test-case files (each with a bad and a good version) | 100,883 (C 54%, C++ 46%), 118 CWEs |
| Mirror's `class` column | **Not the CWE** (an index). Take the CWE from the file name. |
| Header comment names the CWE, `BadSource`, `BadSink` | 100% of bad, 99.9% of good |
| Identifiers containing `bad` / `good` | ~100% of both |
| Bad version has a `FLAW` marker | 84.9% |
| Good version has `POTENTIAL FLAW` | 21.6%. By design: `goodG2B` = good source → *bad sink*. The sink is safe only because of where its data comes from. |
| **bad == good once comments, guards and bad/good/CWE names are scrubbed** | **14,113 rows (14.0%)**: **28.2% of multi-file parts**, 0% of single-file cases |
| Unique scrubbed bad texts | 59,981 / 100,883 (templated variants) |
| Mirror's own test set: bad text found verbatim in its train | **47.1%** |

**Decisions:**
- **Scrub before training:** strip comments, `OMITGOOD`/`OMITBAD` guards, and every identifier
  carrying the CWE or `bad`/`good`/`G2B`/`B2G`. The "shortcut" negative-control variant keeps
  them, to show how much a model learns from names alone.
- **Drop the 14,113 rows whose bad and good versions are identical after scrubbing.** In
  multi-file flow variants, the file that is labeled "bad" often just passes data along; the
  flaw is in another file. No function-level model can learn that label. Keeping these rows
  teaches noise.
- **Ignore the mirror's train/test split** (47% leak). Juliet is training-only anyway. If a
  Juliet validation slice is needed, split **by test-case stem**, so all flow variants of one
  case stay on the same side.
- **De-duplicate templated variants** after scrubbing, or downweight them. 60k unique
  bad texts is the real size.
- **Line labels (Phase 6):** use `FLAW` lines only from bad versions, recorded before
  scrubbing. `POTENTIAL FLAW` appears in good versions too, so it is not a bug location.

**Usable memsafe training rows** (bad/good pairs, after dropping identical rows): oob 20,412 ·
int_overflow 15,786 · double_free 1,644 · null_deref 1,930 · uaf 520. Juliet's
oob/int_overflow volume will swamp PrimeVul's real examples. Phase 2 must cap or reweight it,
and the test set stays real code only.

## 7. What changes in the plan
1. Pair-wise accuracy is a primary metric. Add a length-only baseline and per-length-band reporting.
2. Qwen `max_len` is 2048 with sliding windows. The encoder uses windows throughout.
3. Non-memory vulnerabilities are excluded from training (never used as negatives), via `classes.py`.
4. Keep the official PrimeVul test split, and also report an unseen-project subset.
5. Juliet: scrub, drop the 14% undecidable rows, ignore the mirror split, de-duplicate, cap
   its share of training data.
6. `verify_splits.py` checks the vulnerable rate, to catch inverted mirrors.
7. Sources are pinned (the audit script downloads exactly these revisions). Phase 2 copies them
   into `MANIFEST.json`. When a machine can reach the authors' Google Drive and NIST SARD,
   verify the mirrors against the originals.

| Source | Revision |
|---|---|
| `Andrefty/PrimeVul-v0.1-hf` | `c1d8f5c5ce52955f9921a76f0d24706f7fe379a6` |
| `ASSERT-KTH/PrimeVul` (audited only) | `27ad85f5b7213e219891b6f0c6f03639f24e8c8b` |
| `LorenzH/juliet_test_suite_c_1_3` | `ad16b1c02813663d7df5211d176edd8133a454c2` |
| `Vyber07/cyber-security` (audited only) | `bc7a780571cb67d482250649ab573908b9557873` |
| `Qwen/Qwen3-0.6B` tokenizer | `c1899de289a04d12100db370d81485cdf75e47ca` |
