# Synthetic bug pairs: one bug injected into real code

**Why:** more real fix pairs did not help ([`megavul.md`](megavul.md)), and removing the length
cue did not add bug signal ([`signal.md`](signal.md), [`mixed.md`](mixed.md)). What is missing
is many clean examples where the bug is the only difference.

Juliet has that, but its synthetic style did not transfer to real code. Here the code is
real and only the bug is synthetic:
- `scripts/mutate_c.py` takes a PrimeVul **train** safe function;
- it makes one small edit to the syntax tree (tree-sitter-c), and the mutant must still parse;
- it pairs the mutant with the original.

## The mutators

| class | mutator | edit | length |
|---|---|---|---|
| oob | `rm_bounds_check` | delete `if (<size comparison>) return/goto/…` | shorter |
| oob | `alloc_drop_plus1` | `malloc(n + 1)` → `malloc(n)` | shorter |
| oob | `loop_le` | `i < n` → `i <= n` in a loop that indexes `[i]` | +1 char |
| oob | `index_plus1` | `a[i]` → `a[i + 1]` in a loop `i < n` | longer |
| oob | `size_plus1` | size argument of memcpy, memset, strncpy… `n` → `n + 1` (a literal `4` → `5`) | longer |
| null_deref | `rm_null_check` | delete `if (!p)` / `if (p == NULL) return/…` where p is dereferenced later | shorter |
| uaf | `free_early` | move `free(p);` above the closest earlier statement that uses p | same |
| double_free | `dup_free` | `free(p);` again before a return on a later error path (`{ }` block), p not reassigned | longer |
| double_free | `rm_null_after_free` | delete `p = NULL;` after `free(p);` when p is freed again later | shorter |
| int_overflow | `rm_overflow_check` | delete `if (… _MAX … / overflow …) return/…` | shorter |
| int_overflow | `narrow_size` | a local `size_t n` → `int n` where n sizes an allocation or copy | shorter |

"Delete a check" is a fix in reverse, the most realistic kind.

Each function gives at most one mutant, and rarer mutators choose first. Quotas give a third
each to shorter, same-length and longer mutants.

## The set (`reports/mutations.json`)

**Scan:** 164,307 safe functions of up to 6,000 characters were scanned; 20,344 had at least
one valid mutant.

**Pairs:** 9,924 in all.
- 9,217 train.
- 707 held out from unseen projects: those with crc32(project) % 10 = 0.

**By class:**

| class | pairs |
|---|---|
| oob | 5,839 |
| uaf | 1,666 |
| null_deref | 1,483 |
| int_overflow | 818 |
| double_free | 118 |

That is roughly the class mix of real memory-bug fixes. Double free is rare in both.

**Length is no cue:**
- 32.8% of mutants are shorter than their source, 33.6% the same length, 33.6% longer;
- "the shorter side is buggy" scores 0.425 pair accuracy on them, against 0.879 on PrimeVul
  test.

**Asserted when the set is built:**
- every mutant differs from its source after normalisation;
- mutant texts are unique;
- no mutant or source appears in PrimeVul valid/test or in the benchmark.

## Quality checks

**Self-tests** (`mutate_c.py --selftest`): one hand-written function per mutator, cases that
must give no mutant, and the trace checks below. All pass.

**Hand check:** 50 random train mutants, read diff by diff.
- 45 are clear memory bugs: an out-of-bounds index or copy, a use of a pointer after its free,
  a dereference of an unchecked allocation or lookup, a missing overflow check before an
  allocation.
- 5 are plausible but weaker: two `narrow_size`, two bounds checks whose consequence isn't an
  error return, and one `index_plus1` that may stay inside a larger buffer.
- None was clearly not a bug.

**Leftover traces the check found, now fixed and tested:**
- deleting a check left two blank lines in a row;
- a comment about the deleted check stayed behind (`/* Rough check on arithmetic overflow */`);
- a literal became `4 + 1` instead of `5`.

Only 11 of 9,217 pairs still have an extra blank line (from whitespace-only lines).

**One bug found and fixed:** `dup_free` once put the new `free` inside a brace-less `if` branch,
which changes the control flow. It now uses only returns inside a `{ }` block nested after the
`free`.

## A free check before any GPU (post hoc, exploratory; `scripts/mutation_baseline.py`)

A TF-IDF model trained only on the mutation pairs (`reports/mutation_tfidf.json`):

| | mutants only | mutants + random safe functions |
|---|---|---|
| held-out mutants (unseen projects), pair accuracy | 0.907 | 0.901 |
| **SecVulEval benchmark, length-balanced** | **0.588 [0.565, 0.610]** | 0.576 [0.555, 0.598] |
| benchmark, buggy-shorter / buggy-longer | 0.621 / 0.555 | 0.548 / 0.604 |
| PrimeVul test, length-balanced | 0.518 [0.422, 0.617] | 0.512 [0.412, 0.614] |

- **High scores on held-out mutants are expected.** For one-token edits the edit is the bug:
  `<=`, `+ 1` and `size_t`→`int` score 1.0. A bag of words cannot read context, though:
  `alloc_drop_plus1` scores 0.0 (dropping a `+ 1` looks safer to it) and `free_early` 0.64.
- **It transfers to real bugs.** With no real buggy function in training, TF-IDF reaches 0.588
  on the benchmark.
  - That's above 0.5 in both length groups, and level with the fine-tuned UniXcoder and Qwen
    runs (0.53–0.61).
  - TF-IDF trained on PrimeVul scores 0.510 there.
- **On PrimeVul test it doesn't show:** 0.518. That test has only 24 buggy-longer pairs, too few
  to tell either way.
- **What it learned:**
  - buggy: `<=`, `+ 1`, `i +`, a `free`/`kfree` at the start of a block;
  - safe: `<`, `== NULL`, `( !`, `if (`, `return NULL`, `- ENOMEM`, `>=`.
  These are crude but real bug patterns, the kind we want a model to learn.

This was measured after the set was built and isn't pre-registered. It only shows the
mutants are worth a GPU test; the decision rule is in PLAN.md.
