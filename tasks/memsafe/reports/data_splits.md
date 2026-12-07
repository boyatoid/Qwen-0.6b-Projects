# Phase 2: memsafe datasets (cleaning and splits)

Build: `python3 tasks/memsafe/scripts/prepare_data.py --raw <dir> --download` (~35 s after downloads)
Check: `python3 tasks/memsafe/scripts/verify_splits.py` (exit 0 = every guarantee holds)

`MANIFEST.json` (committed) pins the sha256 of every output file. Two builds with different
worker counts produced **byte-identical** files, so a Kaggle notebook can rebuild the data
from the sources and prove it trains on exactly this data.

## What's in it

| File | Rows | Vulnerable | oob | int_overflow | null_deref | uaf | double_free | Pairs |
|---|---|---|---|---|---|---|---|---|
| `primevul/train` | 172,834 | 2,493 (1.44%) | 1,565 | 357 | 269 | 227 | 75 | 1,881 |
| `primevul/valid` | 23,562 | 335 (1.42%) | 210 | 35 | 54 | 28 | 8 | 269 |
| `primevul/test` | 24,502 | 310 (1.27%) | 187 | 26 | 47 | 38 | 12 | 240 |
| `juliet/clean/train` | 80,910 | 22,865 | 12,040 | 8,737 | 1,239 | 355 | 494 | — |
| `juliet/clean/valid` | 9,792 | 2,790 | 1,607 | 901 | 202 | 18 | 62 | — |

`juliet/shortcut/*` has exactly the same rows and labels as `clean`, with the original text.
`primevul/test_paired` is the 480 paired rows of `test` (240 pairs). The **unseen-project**
subset of test has 4,599 functions, 36 of them vulnerable; its CIs will be wide.

**PrimeVul is the only source of valid and test data.** Juliet is used for training (and a
Juliet-internal valid slice to check the shortcut control), never to report a result.

## PrimeVul: what was removed

| | train | valid | test |
|---|---|---|---|
| Raw rows | 175,797 | 23,948 | 24,788 |
| Non-memory vulnerabilities **excluded** (never negatives) | 2,314 | 256 | 235 |
| Texts with both labels (all copies dropped) | 100 | 0 | 4 |
| Duplicates collapsed | 549 | 2 | 5 |
| Leaked from an earlier split (train→valid, train/valid→test) | — | 128 | 42 |
| **Kept** | **172,834** | **23,562** | **24,502** |

Texts are compared after stripping comments and whitespace. A pair is kept only if it was
intact in the source, both sides survived, and the vulnerable side is a memory class:
train 1,881, valid 269, test 240. Test lost 195 of 435 pairs, mostly to the non-memory
exclusion. The official test split is otherwise unchanged (time-based, as published), so
results remain comparable to PrimeVul papers, minus 42 leaked functions.

**Row order trap.** PrimeVul files list vulnerable functions first (test: rows 510–1058).
Any code that takes "the first N rows", or trains without shuffling, silently sees a
vulnerable-heavy sample. This bit `recall@budget` during Phase 3 (a constant score got
recall 1.0 by position), and is now handled by expected-value tie-breaking in `metrics.py`.
**The Kaggle training loop must shuffle.**

## Juliet: built from the NIST original, not the Hugging Face mirror

The `LorenzH` mirror's good versions lost their functions in 96% of single-file memory test
cases (see the correction in [code_data_audit.md](code_data_audit.md)). `prepare_data.py`
reads the NIST SARD zip and refuses to run unless its sha256 matches NIST's published value
(`ada9d7e1…f38eb`).

**Labels come from Juliet's own markup.** Each function is assigned to the
`#ifndef OMITBAD` / `#ifndef OMITGOOD` block it sits in:
- **Vulnerable:** OMITBAD functions carrying a `FLAW` marker.
- **Safe:** OMITGOOD functions.
- **Excluded:** OMITBAD functions without a marker (they only pass data on), `main`, and
  support code.

| Step | Functions |
|---|---|
| Extracted from 48,069 memory-CWE test-case files | 155,955 (44,877 vulnerable) |
| **Undecidable:** identical to an opposite-label twin after scrubbing | **−33,142 (21%)** |
| Duplicates (templated variants) | −32,111 |
| Kept | 90,702 (train 80,910 + valid 9,792 by test-case stem) |

**Undecidable is the central Juliet finding.** A `badSink` and its `goodG2BSink` twin are the
same code: one is safe only because a *different* function feeds it safe data. No
function-level model can learn that label, so both copies are dropped.

### Giveaways removed by scrubbing (each measured before it was fixed)

| Giveaway | Evidence | Fix |
|---|---|---|
| Comments: `FLAW`, `FIX`, header naming the CWE / BadSource | 100% of rows | Strip all comments |
| `OMITBAD` / `OMITGOOD` guards | in every file | Strip preprocessor conditionals |
| Identifiers with `bad`/`good`/`G2B`/`B2G`/`CWE<n>` | ~100% | Rename to `fn_<hash>` of the name with those tokens removed, so a bad function and its good twin get the **same** name |
| **Numbered good variants** (`goodG2B1`, `goodB2G2`, `good1`; bad is never numbered) | after the first scrub, two neutral names appeared **only** in safe functions (15.6k each) | Strip the digit along with the token |
| **`static`** on good helpers only | 36,217 safe vs 139 vulnerable functions started with `static` | Drop a leading `static` |
| `"Benign, fixed string"` literal | 9,412 safe vs 610 vulnerable | Replace with `"ok"` |

**Left in on purpose**, because these are semantics rather than labels:
- `GLOBAL_CONST_FALSE`, `staticFalse` and similar guards: the flawed code sits in a branch
  that never runs.
- Network-input code (`recv`, `tempInt`): the bad source reads untrusted data.
- Fix logic such as `"data value is too large…"`.

Juliet's C++ `goodG2BObject` classes (742 safe-only rows, 1.2% of safe) are a residual
pattern, noted rather than special-cased. Phase 3's shortcut control measures how much
learnable signal remains.

## `verify_splits.py`: what's guaranteed, and that the checks work
All checks pass on the committed data. Six deliberate corruptions each make it exit 1:

| Corruption | Caught by |
|---|---|
| A file edited without updating the manifest | sha256 check |
| **Labels inverted (the ASSERT-KTH defect)** | base rate 98.56% outside [0.5%, 5%] |
| A CWE-20 vulnerability labeled `oob` | label must equal `classify(cwe)` |
| A train function appended to test | train ∩ test normalised-text check |
| A `FLAW` comment left in Juliet clean | giveaway scan |
| One side of a test pair unpaired | pair integrity check |

The first run of the verifier caught a real bug: Juliet was de-duplicated on exact text, so
whitespace-only variants survived (1,688 duplicates, some with both labels, and 30 texts
shared between Juliet train and valid). Fixed by grouping on the same normalised text the
verifier uses.
