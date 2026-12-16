# Sec-Suite: small specialist bug-hunting models that bigger models call locally

> Branch `Sec-Suite` of `boyatoid/Qwen-0.6b-Projects`. The finished spam/ham project it builds on
> lives on the `Spam-Or-Ham` branch.

## Context
The goal is a **suite of very small specialist models**. Each one is extremely good at one
bug-hunting task. A bigger model (Claude, a local LLM agent) calls them locally, mainly so they
can **point it at things it wouldn't have found on its own**. Usually only one runs at a time,
and each must be light enough not to slow anything else on the machine.

**Model #1 in the suite is the C/C++ memory-safety bug spotter.** It follows the same method as
the `Spam-Or-Ham` project (branch `Spam-Or-Ham`): audit the data first, beat a baseline, prove
wins with paired tests, then attack the model. This plan is the spec for this branch.

Decisions made:
- **Task:** classify each function as `safe` or one of several memory-bug types for now.
  Line-level localization comes later.
- **Data:** audit `Vyber07/cyber-security` first. Fall back to PrimeVul + Juliet.
- **Models:** **Qwen3-0.6B is the main candidate.** Only one model runs at a time, and the task
  needs as much capacity as we can afford. A ~125M code encoder is trained as the
  "how small can it go" comparison. **GLM 5.3 is the distillation teacher** where we need it,
  because it's good at cyber tasks.

What we know about Vyber07 so far (from metadata only; every file returned 401):
- It's tagged text-generation / question-answering, with 6,178 files and many duplicates
  (`__dup1`, the same files in several folders).
- It contains a stray `.openclaude__settings.local.json`.
- It has marketing-style claims ("most comprehensive ever", "PhD-level").
- The only candidates for labeled code are `security-code__*.jsonl`.

**The prior is that it's unsuitable.** Phase 1 settles this.

## 0. Suite design (applies to every model, built once with model #1)

**Callers are LLMs, which changes the design:**
- **Bias toward recall at a fixed alert budget.** The caller can read code and dismiss false
  positives cheaply. What it can't do is notice the function it skipped. So the operating point is
  "top-k suspicious functions per file", or a threshold tuned for recall at ≤N flags per KLOC.
  Report both.
- **Output is structured JSON an LLM can act on:**
  ```json
  {"model":"memsafe-v1","file":"x.c","findings":[{"function":"parse_hdr","lines":[120,164],
    "bug_type":"oob","p_vuln":0.87,"type_probs":{...},"hint_lines":[141,152]}],
   "scanned_functions":42,"elapsed_ms":310}
  ```
  `hint_lines` stays empty until the line-level phase. The models never write prose
  explanations; the caller does that.
- **Main success metric is the lift over the caller alone, not F1 by itself** (Phase 5b).

**Interface, shared by all models:**
- `core/` library: function extraction (tree-sitter), windowing, batching, ONNX runtime loading,
  and the JSON schema.
- A **CLI** (`hunt memsafe path/ --json`) and an **MCP server** (`hunt-mcp`). The MCP server
  exposes one tool per installed model (`memsafe_scan(path, top_k)`), so Claude Code or any MCP
  client can call it directly.
- **Model registry** (`models/<name>/manifest.json`) holds language, task, labels, threshold,
  size and version. Adding model #2 means a new folder, not new plumbing.

**Resource budget (one model loaded at a time; adjustable):**
- CPU by default, using a GPU if present.
- **≤ ~1 GB RAM when loaded, ≤ 4 threads by default** (`--threads`), at low process priority.
- **Lazy-loaded, unloaded after 60 s idle.**
- Qwen3-0.6B as a classifier (backbone + LoRA merged + head), exported to int8 ONNX
  (≈ 600 MB), or Q8 / Q4 if that keeps the classification head intact.
- Throughput target: a 1,000-function repo in a few minutes on a laptop CPU. Measure this; if it
  misses, the encoder tier exists as the fallback.

The **shipped default is Qwen3-0.6B** unless the encoder is not significantly worse (paired
test) at a fraction of the cost. In that case each task can ship whichever tier wins.
Capacity matters here, but measure it rather than assume it.

**Multi-language from the start, at low cost:**
- `core/extract.py` is a **tree-sitter grammar registry**: one small config per language (which
  node types count as functions, how to get names and line spans).
- The first registered languages are C, C++, Objective-C, Rust, Go, Python, Java, JS/TS and PHP.
- The CLI and MCP server take any file or directory and pass each function only to models whose
  manifest lists that language.
- Qwen3 already reads many programming languages, so one model can cover several. Language is
  mostly a *data* question, not an architecture one.
- **Which languages each model covers depends on its bug class:**
  - Memory-safety bugs happen in C/C++/ObjC, in **Rust `unsafe` blocks** and in
    **Go `unsafe`/cgo**.
  - Python/Java/JS/PHP don't have memory bugs (outside native extensions, which are C anyway).
  - Those languages get their own suite models with matching bug classes: injection,
    deserialisation, path traversal, SSRF, and so on.
  - So `memsafe` covers memory-unsafe code, and the web languages come with model #2 onward.

**Future suite members** follow the same template. Candidates: injection in web code, crypto
misuse, race/TOCTOU, unsafe deserialisation, integer issues, secrets/hardcoded creds. Each gets its
own audit → baseline → finetune → attack → lift-eval cycle.

## 1. Task definition (model #1: `memsafe`)
- **Input:** any file or directory. `memsafe` scans functions in C, C++ and ObjC, plus `unsafe`
  regions in Rust and Go (the enclosing function of each `unsafe` block or cgo call).
  - v1 trains on C/C++.
  - v1.1 adds Rust/Go. See Phase 4b.
- **Classes:**
  - `safe`
  - `oob` (CWE-119/120/121/122/125/787)
  - `uaf` (416)
  - `double_free` (415)
  - `null_deref` (476)
  - `int_overflow` (190/191, when it leads to a memory error)
- **Head:** classification head plus calibrated P(vulnerable). No generation (old repo PLAN.md §6).
- **Metrics:**
  - **PrimeVul pair-wise accuracy is primary** (Phase 1: it's the only metric that length can't
    inflate).
  - Report unpaired metrics **per length band**, on the full test set and on the
    **unseen-project subset** (4,635 functions, 70 vulnerable, 68 pairs).
  - Recall@k per file and recall at a fixed flag budget.
  - Vulnerable-class F1 with bootstrap CIs, and macro-F1 over the bug types.
  - PrimeVul **pair-wise accuracy**: does the model score the buggy version above its own fix?
  - Calibration (ECE), because callers will read `p_vuln`.

## 2. Phases

### Phase 1: Data forensics (`audit_vyber07.py`, `audit_code_data.py`) ✅ **done**

> **Outcome** ([Vyber07 report](tasks/memsafe/reports/vyber07_audit.md),
> [PrimeVul/Juliet report](tasks/memsafe/reports/code_data_audit.md)):
> - Vyber07: **no-go**. 0 labeled functions; it's model-generated chat transcripts.
> - `ASSERT-KTH/PrimeVul` mirror: **labels inverted** (82,013 shared functions with identical
>   text, 0 matching labels). Never use it.
> - PrimeVul v0.1 (`Andrefty` mirror): usable.
>   - **Length alone gets AUC 0.824** on the unpaired test set, and points the wrong way inside
>     pairs (the vulnerable side is longer in only 10.8% of them).
>   - 56% of vulnerable functions exceed 512 tokens.
>   - About half of its vulnerabilities aren't memory bugs.
> - Juliet: usable after scrubbing. **14% of rows are undecidable** (bad == good once the
>   shortcuts are removed), and the mirror's split leaks 47%.
>
> The changes these force are folded into §1, Phase 2, Phase 3 and Phase 4 below.

The original Phase 1 spec:
1. The user accepts the HF gate and sets `HF_TOKEN`. Download only the `security-code__*` files
   and the README with `hf_hub_download`. Don't download 16 GB.
2. For Vyber07, report:
   - Schema and row counts.
   - How many rows contain C/C++ (tree-sitter parse).
   - Whether any field is a vuln/safe or CWE label.
   - Exact and near duplicates (MinHash), including across `__dup1` copies.
   - Signs that the text was LLM-generated.
   - Whether CVE IDs and code actually match. Spot-check 50 rows by hand.
   - Licence and provenance.
3. **Go/no-go rule.** Use Vyber07 only if it has at least 2k labeled C/C++ functions after
   de-duplication, with labels that hold up on a manual check of 50 rows. Write the result to
   `reports/vyber07_audit.md`.
4. Run the same audit on **PrimeVul** (real C/C++, de-duplicated, paired vulnerable/patched) and
   **Juliet C/C++ 1.3** (memory CWEs). Check for leakage between them and duplicates across projects.

### Phase 2: Cleaning and splits (`prepare_data.py`, `verify_splits.py`) ✅ **done**

> **Outcome** ([data_splits.md](tasks/memsafe/reports/data_splits.md)):
> - **PrimeVul:** train 172,834 / valid 23,562 / test 24,502 functions (1.3–1.4% vulnerable),
>   with 1,881 / 269 / 240 intact pairs.
>   - Non-memory vulnerabilities are excluded, never used as negatives.
>   - Label conflicts, duplicates and cross-split leaks are removed.
>   - The official time-based test split is kept, plus an unseen-project subset
>     (4,599 functions, 36 vulnerable).
> - **Juliet comes from the NIST original** (sha256-verified). The `LorenzH` mirror lost the
>   good functions in 96% of single-file cases.
>   - Labels come from Juliet's own `OMITBAD`/`OMITGOOD` blocks.
>   - **21% of extracted functions are undecidable** (identical to an opposite-label twin
>     after scrubbing) and are dropped.
>   - Scrubbing also removes three subtle giveaways: numbered good variants, `static`, and
>     `"Benign, fixed string"`.
>   - The `shortcut` variant keeps the giveaways, as a negative control.
> - **Deterministic:** rebuilds are byte-identical, and `MANIFEST.json` pins every file.
> - `verify_splits.py` passes, and fails on 6 deliberate corruptions, including inverted labels.
> - **PrimeVul files list vulnerable rows first.** Training must shuffle, and metrics must
>   not break ties by position.
> - Deferred to Phase 6: recording Juliet `FLAW` line positions as line labels.
> - Juliet's share of the training mix is set per run (`--juliet-cap`), not baked into the data.

### Phase 3: Baselines ✅ **done**

> **Outcome** ([baselines.md](tasks/memsafe/reports/baselines.md)):
> - **TF-IDF is the best ranker**: AUC 0.838, AP 0.131, recall@5% 0.374.
> - **Length alone gets AUC 0.810.**
> - **No model's pair-accuracy CI excludes 0.5.** TF-IDF gets 0.485, length 0.121.
> - cppcheck and flawfinder are near chance on isolated functions.
> - Clean Juliet doesn't transfer to real code (AUC 0.527), and adding it to TF-IDF changes
>   nothing.
> - The shortcut control reaches AUC 0.706 on real code via "comments → vulnerable".
> - **Phase 4 target:** a pair-accuracy CI above 0.5, plus beating TF-IDF on AUC/AP in a paired
>   bootstrap.
> - Metrics live in `scripts/metrics.py`, and model comparisons in `scripts/compare_models.py`
>   (rewritten for AUC/AP/pairs; the spam version only tested F1). `threshold_sensitivity.py`
>   is not ported yet.

- Majority-class baseline, a **length-only baseline** (AUC 0.824 to beat; below chance on pairs), and TF-IDF over code tokens + LogReg.
- **cppcheck and flawfinder** on the same functions. A static analyser is the bar any "AI bug
  hunter" must beat, and the caller could run one itself.
- Reuse `compare_models.py` (McNemar + paired bootstrap) and `threshold_sensitivity.py` unchanged.

### Phase 4: Finetunes and the size/speed tradeoff
- **GPU work runs on Kaggle** (2x T4, Internet on), as in Spam-Or-Ham.
  - Notebooks are thin wrappers around `train_*.py`, built by `notebooks/_build_notebook.py`
    and pinned to a repo commit. `notebooks/kaggle_run.py` pushes them as private kernels over
    Kaggle's REST API (`--dataset` attaches data, `--cpu` for data notebooks), polls them, and
    downloads the outputs.
  - **Data comes from private Kaggle datasets** `boyatoid/qwen-memsafe-processed` (the 8 split
    files) and `boyatoid/qwen-memsafe-raw` (pinned PrimeVul jsonl + the NIST Juliet zip). They
    were made from the output of two CPU notebooks (`memsafe_data_{processed,raw}.ipynb`).
    - A training notebook copies the processed splits in and runs `verify_splits.py` against
      the committed `MANIFEST.json`, so a stale dataset stops it before training.
    - Fallbacks: build from the raw dataset (no downloads), else download and build.
    - All three paths were tested locally (0.4 / 1.2 min). Both Kaggle builds matched every
      pinned hash.
  - Scores come back as `<model>_{valid,test}.npy` plus a metrics JSON from
    `metrics.evaluate()`, so `compare_models.py` can test them against the baselines.
  - The training loop **shuffles** (PrimeVul's row order).
- **What the Kaggle setup needed** (each fix is in the commit log):
  - Downloads:
    - Retries with backoff on Hugging Face 5xx errors.
    - The raw PrimeVul sha256s are pinned, because a silently truncated jsonl once got through.
    - The NIST Juliet zip is fetched with `curl` (NIST's CDN refuses Python's urllib) and then
      sha256-checked.
  - The notebook uninstalls Kaggle's `torchao` 0.10. `peft` 0.21 raises an error on it instead
    of skipping it. A preflight cell builds a tiny LoRA model, so a library clash fails in
    seconds.
  - **Attention on the T4:**
    - With the padding mask, SDPA fell back to its math kernel: 1.1k tok/s, and an OOM at 16k
      tokens per batch.
    - Batches are right-padded and attention is causal, so the mask changes no used logit. The
      trainer now drops it.
    - It also repeats the KV heads, because `enable_gqa` needs flash, which needs cap ≥ 8.
    - The math kernel is disabled on CUDA, so any fallback raises.
    - A startup check compares masked and mask-free logits.
    - Result: 16k tokens per batch runs at 1.5k tok/s with a 6.4 GiB peak (32k: 1.34k tok/s,
      10.2 GiB).
  - Kaggle can leave a pushed version `queued` for hours, holding one of the 2 batch-GPU slots.
    Edit → Save & Run All in the web UI starts it.
- **Trained (2026-12-07 16:01 → 01:57 UTC Dec 8):** `qwen-pv`, `qwen-pv-juliet` (clean, capped 1:1),
  then `qwen-pv-juliet-shortcut`. Full report: [`reports/qwen.md`](tasks/memsafe/reports/qwen.md).
  - **Bar 1 passed:** test pair accuracy 0.642 [0.583, 0.702] (qwen-pv), +0.156 [+0.077, +0.235]
    over TF-IDF.
  - **Bar 2 failed:**
    - ΔAUC vs TF-IDF −0.014 [−0.038, +0.010], not resolved. Qwen is the first model TF-IDF
      doesn't significantly beat on AUC.
    - ΔAP −0.075 (TF-IDF better).
    - Recall@5% 0.27 against 0.37.
    - On AUC it ties length.
  - **vs UniXcoder (paired):**
    - ΔAUC +0.043 [+0.026, +0.062], Qwen better. **Later shown to be seed noise**: reseeding
      the encoder moved its AUC by +0.042, and qwen-pv ties the reseeded encoder on everything
      (`signal.md`).
    - Δpair +0.044 [−0.027, +0.117], not resolved.
    - ΔAP −0.001.
    - Cost: ~12× slower to train and ~10× slower to score.
    - Neither tier ships yet. Training-signal experiments run on the encoder, and the winner is
      re-run on Qwen.
  - **Juliet:** no PrimeVul effect (all Δ not resolved). Type macro-F1 0.30 → 0.37, and the
    first correct `double_free`.
  - **Shortcut control:** no difference from clean on PrimeVul. Δpair +0.029 [−0.027, +0.085].
    Juliet-valid AUC 1.000 against 0.990.
  - **Selection:** validation pair accuracy was 0.03–0.10 optimistic on every run.
- **Score ensemble** (`scripts/ensemble.py`, [`reports/ensemble.md`](tasks/memsafe/reports/ensemble.md)):
  `w·pct(model) + (1−w)·pct(TF-IDF)`, with w chosen to maximise validation AP (pre-registered).
  - The rule picks w = 0.05 for Qwen and 0 for the encoders.
  - Test, against TF-IDF: AUC +0.005 and recall@5% +0.03 (significant); AP unchanged; pair
    accuracy back to chance.
  - The AP objective keeps TF-IDF's repeat-offender hits at the top.
- **Training-signal experiments** (`memsafe-encoder-signal` @ `01dbeeb`, ✅ done:
  [`reports/signal.md`](tasks/memsafe/reports/signal.md)).
  - **Result:** no intervention is a demonstrated improvement.
    - The pre-registered pick (`enc-sig-all`, test raw pair 0.704) is an inverse-length
      detector: AUC 0.24, Spearman with length −0.93.
    - Matched negatives are the most consistent (length-balanced pair 0.67 valid / 0.66
      test), but AUC falls to 0.56, and against the reseeded control the balanced Δ is n.s.
    - Renaming and the line loss show nothing.
  - **Post-hoc findings:**
    - "Shorter is buggy" scores raw pair accuracy 0.879. This led to **length-balanced pair
      accuracy** in `metrics.py`/`compare_models.py` (`scripts/length_balanced_pairs.py`).
    - Seed noise is about ±0.04 AUC.
    - Within project × length decile, no model beats TF-IDF (`scripts/stratified_auc.py`).
  - **Open for the user** (no GPU launched):
    - switch selection and bar 1 to the balanced metric;
    - mixed negatives;
    - two-stage scoring;
    - ≥ 2 seeds per arm;
    - a held-out line-hit check of the `lines` token head.
- **Mixed negatives, 2 seeds** (`memsafe-encoder-mixed`; pre-registered before launch).
  - Decided Dec 8 (user): bar 1 and checkpoint selection switch to **length-balanced pair
    accuracy** (`--select balanced`).
  - Four UniXcoder runs, enc-pv settings: `enc-bal-ctrl-s42/s43` (random negatives) and
    `enc-mix-s42/s43` (`--neg-sampling mixed`: half matched, half random).
  - **Primary endpoint:** pooled test Δ length-balanced pair accuracy, mixed vs control
    (`compare_models.py --pool`: the mean over seeds of B_s − A_s on shared resamples).
  - **Mixed helps only if all three hold:**
    1. the pooled Δbalanced CI excludes 0;
    2. both same-seed Δbalanced point estimates are > 0;
    3. the pooled ΔAUC CI lower bound is > −0.04, so ranking stays within seed noise.
  - Everything else is reported as is, with no re-picking.
  - **Result** ([`reports/mixed.md`](tasks/memsafe/reports/mixed.md)): **mixed does not help.**
    Criteria 1 and 2 pass (pooled Δbalanced +0.070 [+0.003, +0.143]; per seed +0.130 and
    +0.009), but criterion 3 fails (pooled ΔAUC −0.091 [−0.106, −0.078]).
    - Post hoc: the pair gain is mostly seed 42's weak control, and on validation mixed and
      control are tied. Stratified AUC doesn't rise, so mixing takes away the length cue
      without adding bug signal.
    - Under the new bar 1, both mixed runs and the seed-43 control pass; the seed-42 control
      (≈ enc-pv) does not. Bar 2 fails for all four.
    - Open for the user (nothing launched): two-stage scoring (CPU), a second paired benchmark
      to make the balanced metric precise, and the line-hit check.
- **CPU-only follow-ups** (Dec 9, user: "move on all 3, no GPU before checking in").
  - **Two-stage scoring** ([`reports/two_stage.md`](tasks/memsafe/reports/two_stage.md)): **no
    help.** TF-IDF ranks; a model re-orders TF-IDF's top-K slice, with K chosen on validation
    AP. Every re-ranking lowered validation AP, and on test every ΔAP is negative (n.s.).
  - **Line-hit check** (`scripts/line_hits.py`; pre-registered before scoring).
    - Eval: the token heads of enc-sig-lines and enc-sig-all on the vulnerable side of PrimeVul
      valid and test pairs.
    - The window slides over the whole function, so the model is never told where the fix is.
    - Truth lines are the lines the fix replaced or deleted, or the lines around a pure
      insertion.
    - **A head "localises" only if** its test Top-5 hit minus the exact random expectation has
      a pair-bootstrap CI excluding 0.
    - Gradient × input attribution (enc-sig-lines, enc-pv) is reported alongside.
  - **Second pair benchmark** (`scripts/build_pair_bench.py`; rules fixed and committed before
    any model scores it).
    - Source: SecVulEval (HF `arag0rn/SecVulEval`, MIT, pinned revision and sha256).
    - Content: memory-CWE vulnerable/fixed pairs, deduplicated against ALL of raw PrimeVul by
      CVE, commit and normalised text.
    - Size: **2,640 pairs, 599 with the buggy side longer** (PrimeVul test: 240 and 24); 161
      projects; CVEs mostly 2016–2024.
    - It is test-only. Manifest: `reports/secvul_bench.json`.
    - **Pre-registered questions:**
      1. Which models' length-balanced pair-accuracy CI lower bound is > 0.5?
      2. Mixed vs control, pooled over 2 seeds, Δbalanced, with the same pairing as
         `mixed.md`.
      3. Does the order of models agree with PrimeVul test? (Spearman over models, reported
         only.)
    - Scoring moved to Kaggle (user, Dec 9: a day of CPU "is a job for Kaggle"). The job is
      `memsafe-score-secvul`, scoring only and no training.
      - Models are read from the earlier notebooks' outputs.
      - The benchmark is rebuilt there and must reproduce `secvul_bench.json` exactly.
    - `scripts/score_model.py` checks:
      - on CPU it reproduces enc-pv's stored GPU scores to within fp16 rounding (max |Δ| 0.0014;
        268 of 269 pair orderings the same, the one flip a near-tie);
      - the Kaggle job re-checks enc-pv and qwen-pv on GPU.
      - TF-IDF is refit exactly (max |Δ| 0).
  - **Results (Kaggle `memsafe-score-secvul` v1, ~1 h, all 16 scorings and both line-hit runs
    `rc=0`; benchmark rebuilt to the committed manifest; GPU re-check max |Δ| 4.2e-4 enc-pv,
    1.0e-3 qwen-pv).**
    - **Line hits** ([`reports/line_hits.md`](tasks/memsafe/reports/line_hits.md)): **the
      enc-sig-lines head localises** by the pre-registered rule. Test Top-5 − random is +0.126
      [+0.076, +0.177] (Top-5 0.40 vs 0.28). The gain is almost all on fixes that change
      lines; insertion-only fixes are near random. Both heads beat gradient × input. On
      SecVulEval the gain holds at +0.085.
    - **Benchmark** ([`reports/secvul_bench.md`](tasks/memsafe/reports/secvul_bench.md)):
      1. **All 16 fine-tuned models pass bar 1** (balanced 0.527–0.609, CIs about ±0.022);
         TF-IDF does not (0.510). On PrimeVul test only 8 passed.
      2. **Mixed negatives do not replicate:** pooled Δbalanced +0.000 [−0.018, +0.018].
      3. **Model order barely agrees with PrimeVul test:** Spearman +0.25 [−0.37, +0.81]. The
         benchmark is the reference for buggy-vs-fixed comparisons from now on.
      - Post hoc: Qwen holds up on unseen projects (0.59–0.63) where most encoders don't;
        TF-IDF is inverted there (0.35). qwen-pv vs enc-pv Δbalanced +0.017 [−0.011, +0.046].
      - The models PrimeVul liked most (enc-sig-matched, enc-sig-all) leaned on inverse length
        and fall to the bottom.
- **More training data: MegaVul** (Dec 9; user: "build the sets with more data", drive the
  ceiling up before any harness tricks). Pre-registered before any model trains on it.
  - **Data** (`scripts/build_megavul_train.py`, manifest `reports/megavul_train.json`): MegaVul
    C/C++ (Kaggle re-upload of the authors' release, GPL-3.0, sha256-pinned).
    - **3,375 new memory pairs** (PrimeVul train: 1,881) and 177,541 safe functions from the
      same fix commits; 386 projects.
    - Rows sharing a CVE, a commit, the normalised text, or a vulnerable project + function name
      with PrimeVul valid/test or the SecVulEval benchmark are dropped (asserted). Texts already
      in PrimeVul train are dropped.
    - CVEs up to 2022 only, so the benchmark's 2023-2024 pairs (1,084) are later than all
      training data.
    - GPL-3.0. The user's decision (Dec 9): the models will always be open source and never
      sold (made private if they prove dangerous), so training on GPL data is acceptable.
      Releasing MegaVul-trained weights under GPL-3.0 (or a compatible licence) with MegaVul
      credited keeps this clear of the open question of whether weights are derived works.
  - **Data notebook** `memsafe_data_combined.ipynb` (CPU): builds PrimeVul + Juliet + the
    benchmark + MegaVul once on Kaggle, each checked against its committed manifest. Training
    notebooks attach its output (`--kernel`) and re-check the sha256s.
  - **Trainer:** `--train primevul+megavul` (MegaVul pairs join PrimeVul's; its safe functions
    join the negative pool; negatives stay 8x the vulnerable count) and `--train-frac f` (keep
    a fraction f of the vulnerable units). With the default flags, the CPU smoke-test metrics
    are identical to before.
  - **Job** `memsafe_encoder_megavul.ipynb`: UniXcoder, enc-bal-ctrl settings
    (`--select balanced`, random negatives), 3 epochs.
    - `enc-mv-s42/s43`: PrimeVul + MegaVul (5,256 pairs).
    - `enc-half-s42/s43`: half of PrimeVul (about 940 pairs).
    - The controls are the committed `enc-bal-ctrl-s42/s43` (1,881 pairs).
    - Estimate: about 80 min per mv run, 25 min per half run; about 3.5 GPU-hours, under 2 h
      wall.
  - **Pre-registered decision.**
    - Primary endpoint: pooled (seeds 42, 43) Δ length-balanced pair accuracy on the
      SecVulEval benchmark, enc-mv minus enc-bal-ctrl.
    - **More data helps** only if the pooled CI excludes 0 in enc-mv's favour AND both same-seed
      Δ are > 0.
    - Reported, no decision: the same Δ on the benchmark's 2023-2024 and unseen-project
      subsets; PrimeVul test AUC / AP / recall@5% vs TF-IDF (bar 2) and vs the control; the
      learning curve (pooled balanced accuracy at about 940, 1,881 and 5,256 pairs) with the
      pooled half-vs-control Δ.
    - Known confound: an mv epoch has about 2.35x the steps of a control epoch, so "more data"
      also means "more updates".
  - **Result** (Dec 9, [`reports/megavul.md`](tasks/memsafe/reports/megavul.md)): **does
    not help.** Pooled Δ +0.001 [−0.019, +0.023]; per seed −0.007 / +0.010. Half vs control
    −0.025 [−0.045, −0.005] (curve: 0.554 / 0.579 / 0.581). Branch taken: "no help, but
    half < control" → check MegaVul's labels and its fit to PrimeVul on CPU (multi-function
    fix commits, PrimeVul-trained models' scores on MegaVul pairs, a hand sample) before
    using it further. No GPU step until the user agrees.
  - **Label check done** (CPU): 60% of MegaVul pairs come from commits that changed several
    functions (PrimeVul train: 11%), so most extra pairs are likely noisy. Only about 1,350
    are labelled as PrimeVul's are. The benchmark is 71% multi-function too. Proposal: one
    encoder job on PrimeVul + the 1-function-commit MegaVul pairs (2 seeds, about 2.5
    GPU-hours), with the same pre-registered rule.
- **Teach bug patterns, not length** (Dec 9, user: "create training examples that teach bug
  patterns instead of length ... small functions first, then longer").
  - **Data** ([`reports/mutations.md`](tasks/memsafe/reports/mutations.md)): `mutate_c.py`
    injects one memory bug into a real PrimeVul train safe function (11 mutators, 5 classes).
    - 9,217 train pairs and 707 held-out pairs from unseen projects.
    - Length: a third each shorter, same and longer.
    - Hand check: 45/50 clear bugs, 5 plausible, none clearly not a bug.
    - Post hoc: TF-IDF trained on the mutants alone scores 0.588 [0.565, 0.610] length-balanced
      on the benchmark (TF-IDF on PrimeVul: 0.510).
  - **Trainer:** `--train mutations`, `--train primevul+megavul1`, `--short-first N`, and
    `--model <run>/model` to continue from a saved run. Default-flag smoke metrics are
    identical to before.
  - **Job** `memsafe_encoder_mutation.ipynb`: UniXcoder, 2 seeds each (42, 43).
    - `enc-mut-s4x`: mutations only, 2 epochs; epoch 1 uses only functions of at most 1,000
      chars; `--neg-ratio 2`; `--select balanced`.
    - `enc-mut-cur-s4x`: continue from `enc-mut-s4x`, then the control recipe on PrimeVul
      (3 epochs, `--select balanced`).
    - `enc-mv1-s4x`: PrimeVul + the 1,334 MegaVul pairs from 1-function commits (all MegaVul
      safe functions kept, as in enc-mv).
    - Controls: the committed `enc-bal-ctrl-s42/s43`.
    - Estimate: about 3.5–4 GPU-hours, about 2 h wall.
    - Data: `memsafe-combined-jmps` plus the output of the CPU notebook
      `memsafe_data_mutations.ipynb`. That notebook rebuilds the mutants and requires
      `reports/mutations.json` to come out byte-identical.
  - **Pre-registered decision** (written before launch).
    - Primary endpoint: pooled (seeds 42, 43) Δ length-balanced pair accuracy on the SecVulEval
      benchmark, enc-mut-cur minus enc-bal-ctrl.
    - **The curriculum helps** only if the pooled CI excludes 0 in enc-mut-cur's favour AND both
      same-seed Δ are > 0.
    - Second question, same rule: enc-mv1 minus enc-bal-ctrl ("clean MegaVul pairs help").
    - Reported, no decision:
      - enc-mut's absolute benchmark accuracy and its Δ vs control (does synthetic → real
        transfer?);
      - held-out mutant pair accuracy (stage 1 must learn the mutants: if it's below about 0.8,
        stage 1 failed and the curriculum result says nothing about mutations);
      - the benchmark subsets (2023–24, unseen projects, 1-function-commit pairs);
      - PrimeVul test vs TF-IDF;
      - enc-mut-cur vs the mutation-trained TF-IDF (0.588).
    - **What follows** (each GPU step still waits for the user):
      - curriculum helps → a Qwen run on the same recipe, and more and better mutators
        (GLM 5.3 as a judge or generator);
      - only enc-mut transfers, and the curriculum adds nothing → try mixing mutants and real
        pairs in one stage;
      - neither helps → the mutants are too crude for the encoder; measure GLM 5.3 on the
        benchmark before any distillation.
  - **Result** ([`reports/mutation_job.md`](tasks/memsafe/reports/mutation_job.md); job
    `memsafe-encoder-mutation` v1, all 6 runs `rc=0`, 2 h 25 min):
    - **Neither helps by the rule.**
      - Curriculum: pooled +0.012 [−0.007, +0.030]; both seeds gain (+0.015, +0.009), but
        the CI includes 0.
      - Clean MegaVul: −0.001 [−0.018, +0.015].
    - Synthetic only: passes bar 1 (0.552 / 0.534) but is below control, −0.037
      [−0.060, −0.014]. It also trails TF-IDF trained on the same synthetic bugs by −0.045.
      Its second (all-lengths) epoch overfits the synthetic bugs, so both seeds kept epoch 1.
    - Curriculum vs `tfidf-mut` on the benchmark: +0.004 [−0.024, +0.030], a tie.
    - Held-out synthetic bugs: curriculum 0.88–0.90; real-data-only models (controls included)
      0.59–0.67. Those get `<` → `<=` loop bounds backwards (right on 1–13% of pairs).
    - Post hoc: the curriculum gains on oob, +0.034 [+0.009, +0.059], where 59% of the
      synthetic bugs are.
    - Bar 2 still fails for every run.
    - Branch taken: **neither helps → measure GLM 5.3 on the benchmark** (and a CPU score
      combination with `tfidf-mut`). Fixing stage 1 (one synthetic epoch, mixed with real
      pairs, more int_overflow/double_free mutators) is the GPU option, if the user wants it.
- **GLM 5.3 on the SecVulEval benchmark** (Dec 9; the pre-registered next step after the
  mutation job). Written after the 50-pair pilot ran, but before anyone looked at its
  accuracy; the pilot was read for cost, parse failures and truncation only.
  - **Setup.**
    - `scripts/llm_bench.py`, run through NanoGPT.
    - One call per function: GLM never sees both sides of a pair.
    - Prompt version `v1`, temperature 0, pairs in the fixed shuffled order (seed 0).
    - Every response is cached.
  - **Budget:** $25.32 in total, for this part (user).
    - Pilot: about $0.9.
    - `z-ai/glm-5.3` (low reasoning): all 2,640 pairs, measured at about $4.30, `--budget-usd 6`.
    - `z-ai/glm-5.3:thinking` (high reasoning): the first 600 pairs of the same order, about
      $9, `--budget-usd 11`. All 2,640 pairs would cost about $41, which is over budget.
    - Worst case in total, about $18.
  - **Primary measure:** length-balanced pair accuracy with a 95% CI.
    - The low tier is measured on all pairs; the high tier on its 600.
    - Both are compared with `enc-mut-cur-s42` (the best encoder, 0.596 on all pairs),
      `enc-bal-ctrl-s42/s43` and `qwen-pv`, on the same pairs, with a paired bootstrap.
  - **Distillation is worth pursuing** only if a GLM tier's CI lower bound is above the best
    encoder's point estimate on the same pairs. Otherwise GLM is no better a teacher than what
    we have, and distillation from it is dropped.
  - **Reported, no decision:**
    - AUC over functions;
    - the subsets (2023–24, unseen projects, 1-function commits, per class);
    - bug-type accuracy;
    - the tie rate;
    - the low vs high tier on the 600 shared pairs.
  - **Amendment** (before the full run, and still before any pilot accuracy was read):
    - The high-reasoning pilot can't be used. My command line let the 8k cap override the 16k
      one, so 63 of its 100 answers were cut off before any verdict.
    - The user chose **low reasoning on all 2,640 pairs only**. The high tier is dropped, and
      about $20 of the budget stays unspent.
    - The rule above now applies to `glm53-low` on all pairs against `enc-mut-cur-s42`'s 0.596.
    - The high pilot is reported for cost and truncation only, never for accuracy.
    - Pilot billed cost: low $0.077; high $0.707.
  - **Result** ([`reports/glm53.md`](tasks/memsafe/reports/glm53.md)): all 2,640 pairs, $3.33
    billed, 0 errors, 12 unparseable answers.
    - `glm53-low` scores 0.558 [0.540, 0.577]. Its lower bound is below 0.596, so **no
      distillation from GLM 5.3 (low)**.
    - Paired: −0.038 vs `enc-mut-cur-s42` and −0.043 vs `qwen-pv`, both CIs below 0.
    - It ties within 36% of pairs (only 21 distinct probabilities).
    - Its one edge is ranking across functions: AUC 0.547 vs 0.513–0.518, +0.03 against every
      model. When it flags a bug, it names the right class 59% of the time.
    - Spent about $4.12 of $25.32. High reasoning is untested (over budget).
- **Score blend with the synthetic-bug TF-IDF** (Dec 10; CPU only). Written before any
  blended score was computed. `tfidf-mut` (TF-IDF trained only on synthetic bugs) catches
  injected bugs far better than any encoder (held-out 0.949) and ties them on real pairs, so
  their errors may differ. `scripts/combine_scores.py`.
  - **Blend:** `s = w·pct(model) + (1−w)·pct(tfidf-mut)`, pct = percentile rank within the split.
  - **Primary, fixed w = 0.5** (nothing fitted): pooled benchmark Δ length-balanced pair
    accuracy, blend(`enc-mut-cur-s42/s43` + tfidf-mut) minus `enc-mut-cur-s42/s43`
    (`compare_models.py --pool`). It **helps** only if the pooled CI excludes 0 and both seeds
    gain.
  - **Same rule, separate questions:** blend(`enc-bal-ctrl-s42/s43`) vs `enc-bal-ctrl-s42/s43`;
    blend(`qwen-pv`) vs `qwen-pv` (one model: its CI must exclude 0).
  - **Secondary, reported only:** w tuned on the 0.05 grid to maximise PrimeVul **valid**
    length-balanced pair accuracy (ties to larger w), then applied once to the benchmark and
    test; PrimeVul test vs TF-IDF (bar 2); held-out mutants; the benchmark subsets.
  - **Exploratory:** blend(`enc-mut-cur-s42` + `glm53-low`) at w = 0.5, benchmark only.
  - **Result** ([`reports/combine.md`](tasks/memsafe/reports/combine.md)):
    - Primary blend: +0.012 [−0.006, +0.030], **no help**. The curriculum encoder already saw
      the synthetic bugs.
    - The ctrl blend **helps**, +0.025 [+0.007, +0.044] (both seeds gain). The Qwen blend
      **helps**, +0.023 [+0.001, +0.045].
    - `bl-qwen-pv` scores 0.624 [0.600, 0.646], the best so far on the benchmark.
    - All of the gain is on projects never trained on (+0.17) and on 2023–24 CVEs (+0.09).
    - It costs whole-repo ranking: PrimeVul test AUC 0.824 → 0.727. So it's a pair or
      re-check tool, not a ranker.
    - The w tuned on valid did worse than a fixed 0.5.
- **Qwen curriculum + control** (Dec 10, user's choice; built and CPU-tested first, launched
  only on the user's go-ahead). This departs from the earlier rule that a Qwen run follows
  only if the encoder curriculum helped (it didn't, +0.012 [−0.007, +0.030]): the user asked
  whether the larger model uses the synthetic stage better. No MegaVul.
  - Runs, seed 42, `qwen-pv` settings with `--select balanced`: `qwen-mut-s42` (synthetic bugs,
    short first, 1 epoch) → `qwen-mut-cur-s42` (PrimeVul, 2 epochs, from that adapter via
    `--init-adapter`), against `qwen-ctrl-s42` (PrimeVul, 2 epochs, fresh LoRA).
  - **Primary:** benchmark Δ length-balanced pair accuracy, `qwen-mut-cur-s42` minus
    `qwen-ctrl-s42`. It **helps** only if the CI excludes 0. One seed only, a stated limitation.
  - **Reported only:** held-out mutant accuracy, subsets, PrimeVul test vs TF-IDF, and the
    comparison with `qwen-pv`.
  - **Built** (`670b7e8`, `87e146f`; notebook `memsafe_qwen_mutation.ipynb`):
    - `--init-adapter`, with default smoke metrics identical before and after, and an exact
      adapter reload (logit diff 0);
    - score jobs that start as soon as their run finishes;
    - a quota guard that skips scoring that would end past about 6 h 05 min.
    - Estimate about 5.6 h wall time. Waiting for the user's go-ahead.
  - **Result** ([reports/qwen_mutation.md](tasks/memsafe/reports/qwen_mutation.md)): training
    took 4 h 51 min. Benchmark scoring ran out of GPU memory (32k-token batches; Qwen needs
    16k on a T4), fixed in `d823e94` and redone by a scoring-only job.
    - **Primary: −0.013 [−0.038, +0.013], the curriculum does not help Qwen.**
    - `qwen-ctrl-s42` scores 0.621 [0.598, 0.643], the best single model so far. The curriculum
      removes the length lean (0.606 / 0.611 by direction) but doesn't raise the level.
    - On PrimeVul test the curriculum costs AUC (−0.101): the balanced rule kept its epoch 1.
    - Post hoc: Qwen (2 plain runs) beats the encoder (2 plain runs) by +0.031 [+0.009,
      +0.055] on the benchmark. The tfidf-mut blend gain does not replicate on the new Qwen run
      (−0.012). Rank agreement between the benchmarks is now +0.435 over 28 models.
- **Next round (Dec 10, user: "do 1-5, pause on anything before uploading to Kaggle"):**
  ensembles, a label-ceiling check, cleaned training labels, a Qwen3-1.7B size test and wider
  input. Every Kaggle step waits for the user.
  - **Ensembles of the trained models** (CPU, written before any ensemble score is computed).
    Each ensemble is the plain mean of its members' percentile ranks within a split
    (`combine_scores.py --members`). Members are fixed by rule, not by benchmark score:
    - `ens-qwen`: every Qwen run trained on real PrimeVul data (`qwen-pv`, `qwen-pv-juliet`,
      `qwen-pv-juliet-shortcut`, `qwen-ctrl-s42`, `qwen-mut-cur-s42`). Not `qwen-mut-s42`
      (synthetic bugs only).
    - `ens-enc`: every fine-tuned encoder trained on all of PrimeVul (`enc-pv`, `enc-pv-juliet`,
      `enc-mbert-pv`, `enc-ettin-pv`, `enc-bal-ctrl-s42/s43`, `enc-mix-s42/s43`,
      `enc-sig-ctrl/matched/rename/lines/all`, `enc-mut-cur-s42/s43`, `enc-mv-s42/s43`,
      `enc-mv1-s42/s43`). Not `enc-half-*` or `enc-mut-s42/s43`.
    - `ens-all`: 0.5 × pct(`ens-qwen`) + 0.5 × pct(`ens-enc`).
    - **Primary:** benchmark Δ length-balanced pair accuracy, `ens-qwen` − `qwen-ctrl-s42`
      (the best single model, picked on the benchmark, so the comparison is conservative).
      "Helps" only if the paired-bootstrap CI excludes 0.
    - Secondary, same test: `ens-enc` − `enc-mut-cur-s42` (best encoder) and `ens-all` −
      `qwen-ctrl-s42`. Reported: PrimeVul test against TF-IDF (bar 2), the subsets, AUC.
    - **Result** ([reports/ensemble_n.md](tasks/memsafe/reports/ensemble_n.md)): none helps.
      `ens-qwen` +0.006 [−0.014, +0.029], `ens-enc` +0.008 [−0.012, +0.028], `ens-all` 0.639,
      +0.018 [−0.006, +0.041]. Bar 2 still fails. The models share their mistakes.
  - **Label ceiling of the benchmark** (`scripts/verify_pairs.py`, NanoGPT GLM 5.3 low
    reasoning, prompt `verify-v1`, budget ≤ $4; written before any verdict is read).
    - GLM sees the before-function, the diff, CVE/CWE ids and the commit message, and answers:
      is there a memory-safety bug in this function that the change removes (yes / no /
      unclear), and could an expert find it without the diff (detectable yes / no)?
    - **Check on GLM:** the first 40 pairs of the run's shuffled order are judged by hand,
      blind to GLM's answers. Agreement on yes vs not-yes is reported; below 75% the verdicts
      are reported as rough only and nothing is built on them.
    - Reported: the verdict shares; the implied ceiling for pair accuracy, 1 − share(no)/2
      (a "no" pair is a coin flip for any model); and the benchmark length-balanced pair
      accuracy of every model on the yes, no/unclear and yes-and-detectable subsets.
    - Use: if models score clearly higher on "yes" pairs, the yes subset becomes a secondary
      benchmark (`secvul-verified`), reported next to the full one, never instead of it.
    - Caveat to state: an LLM's "yes" may favour obvious bugs, which models also find easier,
      so a higher score on "yes" pairs is partly selection. The "no" subset's score near 0.5
      is the cleaner evidence of label noise.
    - **Result** ([reports/label_ceiling.md](tasks/memsafe/reports/label_ceiling.md)): GLM agrees
      with the blind hand check on 36/39 pairs (92%). Only 1,159 pairs (44%) are real in-function
      memory fixes (77% of 1-function commits, 31% of multi-function ones), so the full
      benchmark's ceiling is about 0.72. On confirmed pairs the best models reach 0.65–0.68, so
      most of the gap is still the models. Doubtful pairs score 0.55–0.62, not 0.5. $2.36.
  - **Next Qwen runs** (written before any of them is trained; two Kaggle notebooks, each waits for
    the user). All use `qwen-ctrl-s42`'s recipe (PrimeVul, 2 epochs, `--select balanced`, seed 42)
    with exactly one change, and `qwen-ctrl-s42`'s committed benchmark scores are the comparator.
    One seed each, a stated limitation. Primary for each: benchmark Δ length-balanced pair
    accuracy against its comparator; "helps" only if the paired-bootstrap CI excludes 0.
    - `qwen-clean-s42` (notebook `memsafe_qwen_next.ipynb`): drops the PrimeVul training pairs
      GLM did not confirm (`--verified-pairs reports/runs/verify/primevul-train-v1.jsonl`, keeps
      yes and too_long; unpaired rows untouched). GLM confirmed 1,383 of 1,881 pairs, said no to
      427, and 63 were too long to check, so the run drops 435 pairs (23%; $2.08). The same check
      on MegaVul's 3,375 pairs ($3.36) confirmed 2,073 (61%), rejected 1,277, 18 too long; no
      run uses them yet. Secondary: the same test on the confirmed
      benchmark pairs (`secvul-verified`).
      **Result** ([reports/qwen_next.md](tasks/memsafe/reports/qwen_next.md)): **does not help;
      clearly worse**, −0.044 [−0.069, −0.017] (0.577 vs 0.621); on confirmed pairs −0.052
      [−0.099, −0.006]. Filtering pairs is the wrong use of the verdicts, so the PrimeVul +
      MegaVul confirmed-pairs run is dropped as planned.
    - `qwen-long4k-s42` (same notebook): 4,096-token windows, stride 3,584, so most functions are
      read whole. Secondary: the pairs whose longer side is over 6,500 characters (218 pairs,
      where `qwen-ctrl-s42` scores 0.454).
      **Result** (Dec 13, [reports/qwen_next.md](tasks/memsafe/reports/qwen_next.md), scored by
      `memsafe-score-qwen-long4k`): **4k windows do not help**, −0.014 [−0.040, +0.012]. On the
      218 long pairs +0.023 [−0.050, +0.096] (0.537 vs 0.560, ties as half; the 0.454 above
      counted the control's 36 ties as wrong). So the 1.7B-at-4k test does not follow.
    - `qwen17-s42` vs `qwen06-1ep-s42` (notebook `memsafe_qwen_size.ipynb`): Qwen3-1.7B vs
      Qwen3-0.6B, both 1 epoch (2 epochs of 1.7B don't fit a 12 h session), final PrimeVul eval on
      a fixed subset (`--eval-limit 8000`). Here the comparator is the 1-epoch 0.6B run, not
      `qwen-ctrl-s42`. Secondary: confirmed benchmark pairs. If 1.7B helps, it is a teacher for
      0.6B, not a model to ship (8 GB machine, CPU speed).
      **Result** ([reports/qwen_size.md](tasks/memsafe/reports/qwen_size.md)): **1.7B helps**,
      +0.037 [+0.009, +0.067] (0.601 vs 0.564); on confirmed pairs +0.070 [+0.023, +0.119].
      Post hoc: 1 epoch of 1.7B ties our best model (2-epoch `qwen-ctrl-s42`, −0.020
      [−0.051, +0.010]), so it is not yet a better teacher. 166 vs 102 min per epoch.
      **Compressed** (Dec 12, screening): 1.7B at w8 is a 2.08 GB file, peaks at 1.65 GB on the
      fixture scan (2.66 GB on a 10.8k-char function) and is about 2× slower than 0.6B on CPU;
      on the first 600 benchmark rows its score drift matches the 0.6B w8's
      ([reports/quantization.md](tasks/memsafe/reports/quantization.md)). So a stronger 1.7B
      could ship at w8 within the user's ~2 GB ceiling for typical scans.
    - `qwen17-ep2-s42` (notebook `memsafe_qwen17_ep2.ipynb`; pre-registered Dec 13, before
      launch): a second epoch of the 1.7B, continuing `qwen17-s42`'s adapter with the same
      settings and `--epoch-offset 1` (epoch 2's negatives, not a repeat of epoch 1's). Stated
      differences from a true 2-epoch run: the LR schedule restarts (warmup, cosine over one
      epoch) and AdamW state restarts. One seed.
      **Primary:** it qualifies as a distillation teacher (and as a ship candidate at w8) iff its
      benchmark Δ length-balanced pair accuracy vs `qwen-ctrl-s42` has a CI lower bound > 0.
      **Secondary, reported only:** the same on the 1,159 confirmed pairs; Δ vs `qwen17-s42` (does
      the second epoch help the 1.7B); ΔAUC. If it does not qualify, distillation from it stops
      and the 1.7B stays shelved.
      User asked (Dec 13) whether to give the 1.7B 4k windows too: not in this run (it would mix
      two changes). It becomes the next single-change test only if `qwen-long4k-s42` passes its
      own rule above; note that at 4k, eager attention needs an estimated +0.8 GB on long
      functions, past the ~2 GB ceiling, so shipping it would also need chunked attention or a cap.
      **Result** (Dec 13, [reports/qwen_size.md](tasks/memsafe/reports/qwen_size.md)): **does not
      qualify**, −0.009 [−0.037, +0.019] (0.612 vs 0.621). Secondary: confirmed pairs +0.030
      [−0.018, +0.079] (0.683 vs 0.653); vs `qwen17-s42` +0.011 [−0.014, +0.034]; ΔAUC −0.002
      [−0.008, +0.005]. Per the rule, distillation from it stops and the 1.7B stays shelved.
      231 min of training, 268 min in all.
  - **Multi-pass voting** (user, Dec 13: "if it looks at a file 3 times and some of the same
    functions keep coming up they get ranked higher"). The classifier is deterministic, so each
    pass scores an equivalent rewrite of the function (`scripts/tta_variants.py`): the original,
    comments removed (string-aware, line numbers kept), and identifiers renamed (`c_rename`, one
    mapping per function, seed 0; keywords, macros, allocator/copy APIs and called names kept).
    `scripts/vote_scores.py` combines them. Model: `qwen-ctrl-s42`.
    **Screening, PrimeVul valid only** (600 rows, 269 pairs; local fp32 ONNX):
    pairs whose order flips vs the original: no comments 15.6%, renamed 32.3%, a second renaming
    31.6%. Length-balanced pair accuracy: original 0.662; no comments 0.635; renamed 0.633;
    vote original + no comments + renamed 0.686 (raw 0.734 vs 0.699); vote original + two
    renamings 0.646. The planned set (original + no comments + renamed) is kept.
    **Pre-registered (Dec 13, before any benchmark score of a rewrite exists):**
    **Primary:** the vote of those three passes on the 2,640 benchmark pairs: a pair is correct
    if the buggy side outscores its fix in at least 2 of 3 passes (a 1.5-vote split is a tie,
    0.5). Endpoint: Δ length-balanced pair accuracy vs single-pass `qwen-ctrl-s42` (0.621),
    paired bootstrap (`compare_models.py`). **Voting helps iff the CI lower bound > 0.** One
    model, one renaming seed.
    **Secondary, reported only:** the soft vote (mean percentile over passes; AUC/AP too); each
    rewritten pass alone; the 1,159 confirmed pairs; raw pair accuracy. If voting helps, the
    harness gets `--passes 3` (votes per finding); the default stays 1 pass unless the user picks.
    GPU: notebook `memsafe_tta.ipynb`, about 1 h (user chose Kaggle GPU).
    **Result** (Dec 14, [reports/multipass.md](tasks/memsafe/reports/multipass.md)): **voting does
    not help**, +0.001 [−0.010, +0.012] (0.623 vs 0.621). Secondary: soft vote −0.034; comments
    removed alone −0.008 (n.s.); **renamed alone −0.069 [−0.097, −0.042]** (−0.075 on confirmed
    pairs): the model leans on variable names. Not added to the harness. Follow-up candidate:
    Qwen trained with `--rename-ids`, judged on robustness to renaming without losing accuracy.
  - **Names vs bugs** (user, Dec 14: "the model is learning variable names instead of the actual
    bug"). Partly: renamed, `qwen-ctrl-s42` still scores 0.552 [0.529, 0.575], above chance, and
    the 0.069 drop mixes names used as shortcuts with unfamiliarity (training never showed
    `v0`-style code). `qwen-rename-s42` (notebook `memsafe_qwen_rename.ipynb`): `qwen-ctrl-s42`'s
    exact recipe plus `--rename-ids 0.5` (half the training units renamed, one mapping per
    pair, fresh each epoch). Scored on the original benchmark and on the identical renamed copy
    `qwen-ctrl-s42` was scored on (sha256 `e8424152…`, asserted in the job). One seed.
    **Pre-registered (Dec 14, before launch):**
    **Primary (robustness):** on the renamed benchmark, Δ length-balanced pair accuracy
    `qwen-rename-s42` vs `qwen-ctrl-s42` (0.552); CI lower bound > 0.
    **Guard (accuracy kept):** on the original benchmark, Δ vs `qwen-ctrl-s42` (0.621); CI lower
    bound ≥ −0.02. Rename training is adopted only if both hold.
    **Secondary, reported only:** each model's gap original − renamed; the 1,159 confirmed pairs
    (both texts); PrimeVul valid; PrimeVul test vs TF-IDF.
    **Result (Dec 16, `reports/names.md`): not adopted.** Primary +0.027 [−0.001, +0.056] (renamed
    0.552 → 0.579) fails narrowly; guard −0.012 [−0.037, +0.014] fails. Reported only: the
    original − renamed gap roughly halved, 0.069 → 0.031 (difference −0.039 [−0.072, −0.008], CI
    computed afterwards); on confirmed pairs 0.075 → 0.015. Caveat: the selection rule kept epoch 1
    (control: epoch 2), whose ranking is weak: PrimeVul test AUC 0.646 vs 0.824. Layer 2
    (name-blind harness) doesn't qualify: 0.579 vs the 0.601 bar. One seed.
  - **After the recipe is settled** (user, Dec 12: "we might be able to look at smaller models
    again"): re-test the 125M encoder with the winning recipe (cleaned labels, window length,
    any distilled labels), exported to ONNX to check the 1 GB budget. If a 2-epoch 1.7B clearly
    beats `qwen-ctrl-s42`, distil it into 0.6B and the encoder (score unlabelled functions with
    1.7B, train the small model to match).
- **TPU backup shelved** (Dec 11, user: the queue times are too long). The probe
  `memsafe-tpu-probe` sat queued about 7.5 h and never started, so no TPU time was used and the
  TPU code (`tasks/memsafe/tpu/`) was never tested on real hardware. The code stays in the repo,
  verified only on CPU-emulated XLA; no result uses it. Kaggle's T4 GPUs remain the only
  training compute.
- **Record of every job** (Dec 9, user): a PRIVATE Hugging Face model repo,
  `boyatoid/memsafe-runs`. `scripts/hf_publish.py` uploads each downloaded Kaggle job folder
  unchanged to `jobs/<name>/` (weights, metrics, scores, logs, kernel.log). Before uploading it
  scans every text file for credential-like strings and stops if it finds any. It never changes
  an existing repo's visibility. Every new job is published after download.
  - **What follows** (each GPU step still waits for the user):
    - Helps → data is a lever: Qwen on PrimeVul + MegaVul next (an mv epoch is about 2.35x
      longer, so likely 1 epoch, about 4 GPU-hours), then look for more pairs and use
      distillation to multiply them.
    - No help, and half ≈ control (flat curve) → the amount of this kind of data is not the
      limit: measure GLM 5.3 on the benchmark before any distillation, and try model or
      objective changes instead.
    - No help, but half < control → the curve rises on PrimeVul but MegaVul doesn't add to
      it: check MegaVul's labels and its fit to PrimeVul before using it further.
  - New trainer flags:
    - `--select pair`;
    - `--neg-sampling matched` (same project, nearest length);
    - `--rename-ids` (`scripts/c_rename.py`);
    - `--line-loss` (a token head on the tokens the fix changed).
  - Five UniXcoder runs: a reseeded control, then each change alone and all three together.
  - The winner is the highest validation pair accuracy. Each run is paired-tested against
    `enc-pv` on test.
  - All three: 2 epochs, 16k tokens per batch, data from the processed dataset, commit
    `3e2c6f3`.
  - Two epochs rather than three, so all three runs fit one 12 h session (~9.5 h). The best
    epoch is kept by validation.
  - The exact notebook is `notebooks/memsafe_qwen.ipynb`.
- **`train_qwen.py` as built** (smoke-tested on CPU):
  - LoRA r=32 on all attention/MLP projections + the 6-class score head; fp16 autocast on T4;
    gradient checkpointing; mask-free causal attention (see above).
  - Each epoch: all 1,881 train pairs (both sides in the same micro-batch), the unpaired
    vulnerable functions, 8x fresh random safe functions; optionally capped Juliet.
  - Loss: CE (bug classes sqrt-inverse-frequency weighted) + a pairwise ranking term
    `softplus(-(s_vuln - s_patched))`, s = log-odds of "some bug". This is the term aimed
    at pair accuracy.
  - Long functions: a pair's training window is centred on where the two sides differ; eval
    max-pools P(vulnerable) over sliding 2048-token windows.
  - Best epoch by mean(pair_acc, AUC) on a fixed valid subset; final numbers from
    `metrics.evaluate()` on full valid + test.
- **Qwen3-0.6B (primary):**
  - Port `train_qwen.py` (same hand-written loop, LoRA, `--smoke`, metrics JSON). Change the
    labels, set `max_len` to 2048, and add sliding windows with max-pooling for longer functions
    (18% of vulnerable functions exceed 2048 tokens).
  - Also try a **full finetune or a higher LoRA rank**. Code bugs need more capacity than spam did.
  - Keep the classification head, which means no thinking tokens at inference (old PLAN.md §6).
    The model's "reasoning" lives in its weights; at inference it does one forward pass per function.
- **Encoder (comparison tier):** `microsoft/unixcoder-base` (125M) with a classification head.
  **Built: `train_encoder.py`** (smoke-tested on CPU).
  - It runs `train_qwen.py`'s loop with `--arch encoder`. Sampling, CE + pair loss,
    diff-centred training windows, sliding-window max-pool at eval, best-epoch selection and
    `metrics.evaluate()` are identical, so the tiers differ only in the model.
  - Full fine-tune of all 125.9M weights at lr 2e-5.
  - Windows are `<s> <encoder-only> </s>` + 1020 code tokens + `</s>` (UniXcoder's
    encoder-only format; 1026 positions). The padding mask is always passed (bidirectional
    attention).
  - 8k tokens per batch, conservative because masked attention may use the math kernel on a T4.
  - Saves the whole model.
  - The decoder path is unchanged: Qwen smoke outputs before/after this change are compared
    in the commit.
  - `memsafe_encoder.ipynb` (`_build_notebook.py --only encoder`) runs `enc-pv` and
    `enc-pv-juliet`, one per GPU.
  - **Trained** on Kaggle (`boyatoid/memsafe-encoder`, commit `9088bc1`, 3 epochs, 40 min for
    both runs). Full report: [`reports/encoder.md`](tasks/memsafe/reports/encoder.md).
    - **Bar 1 passed:** test pair accuracy is 0.598 [0.540, 0.656] (enc-pv) and 0.596
      [0.540, 0.654] (+ Juliet), and +0.11 over TF-IDF in a paired test. It's the first model
      here that beats chance on buggy-vs-fixed pairs.
    - **Bar 2 failed:** ΔAUC −0.057 and ΔAP −0.074 vs TF-IDF (TF-IDF better), and AUC is also
      below length alone.
    - **Juliet:** AUC +0.017 (significant), type macro-F1 0.24 → 0.32, no change on pairs.
    - **Post hoc, `scripts/repeat_offenders.py`:** most of TF-IDF's AP comes from 330 test
      functions (1.3%) whose project + name is vulnerable in train. They account for 38 of its 50
      top-1% hits. Without them, AP is 0.054 for TF-IDF against 0.044–0.049 for the encoder,
      within CIs. Future reports add these columns next to the unchanged bar.
  - **Base comparison** (`memsafe-encoder-bases` @ `c88dc28`, 65 min): ModernBERT-base and
    Ettin-150m against UniXcoder, PrimeVul only, lr 5e-5. No pair-accuracy difference is
    significant (test pair 0.562 / 0.596 / 0.598).
    - ModernBERT's validation-picked checkpoint (epoch 1) ties length on AUC. The mean-of-AUC-
      and-pair selection rule rewards the length shortcut, so future runs select on validation
      pair accuracy.
    - **UniXcoder stays the encoder.** It's the cheapest and as good as either. Four different
      bases/sizes land within ~0.05 on pairs, so the training signal is the bottleneck.
- **Size/speed table**, one row per model, measured under the thread cap:
  - Params, fp32 and int8 disk size, and peak RAM.
  - Functions per second.
  - Recall@k, F1 and pair-wise accuracy.
- Ship Qwen unless a smaller model is not significantly worse (paired test).
- Add a row for GLM 5.3 used directly as a classifier: the ceiling the student is chasing.
- Set expectations: published PrimeVul results are low, and even big LLMs score around the 50s on
  pair-wise accuracy. The real success bar is beating cppcheck and TF-IDF on real code, plus
  showing lift in Phase 5b.


### Phase 4b: More languages for memsafe (v1.1)
- **Data:**
  - **CVEfixes** and **MegaVul** (fix-commit functions in many languages), filtered to memory CWEs.
  - **RustSec advisories** tagged `memory-corruption` / `memory-exposure`, joined to their fix
    commits.
  - Go CVEs that involve `unsafe`/cgo.
  - Run each through the same Phase 1 audit and Phase 2 split rules.
- **Zero-shot first:** score the v1 C/C++ model on Rust/Go test functions *before* adding their
  data. That transfer number is a finding in itself. Then finetune on the mix and report
  **results per language.** Rust/Go data will be small: hundreds of functions, not thousands.
  Report CIs honestly, and use GLM 5.3 augmentation (4c) here first.
- **Cost of this phase:**
  - A grammar config per language (done in `core/`).
  - Extra data loaders.
  - Per-language columns in the results tables.
  - No change to the model or the training loop.

### Phase 4c: Distillation from GLM 5.3 (only if Phase 4 data is the bottleneck)
Run this if the Qwen learning curve (train on 25/50/100% of the data) is still rising, or if bug
types are under-represented (likely for `double_free` and `uaf` in real code).
- **Soft relabelling:**
  - GLM 5.3 scores each *training* function with class probabilities and suspicious lines.
  - Qwen trains on a mix of ground truth and teacher soft labels (KL loss on the head).
  - Teacher line picks also give Phase 6 more line labels.
- **Hard-example mining:**
  - GLM explains why a function is vulnerable or patched.
  - Qwen sees only the label, not the explanation. That keeps the classification head.
  - Use the explanations only to find label errors in PrimeVul.
- **Synthetic augmentation:**
  - GLM writes semantics-preserving variants of real buggy and patched pairs.
  - Each variant must still compile, and the bug must reproduce under ASan/UBSan where a harness
    exists. Otherwise drop it.
- **Rules carried over from old PLAN.md §5:**
  - The teacher never sees val/test.
  - Measure teacher–ground-truth agreement on a labeled slice before trusting it.
  - Report results with and without distillation through the paired tests.
  - Check that GLM's licence/terms permit training on its outputs.
- **Running it:** a GLM 5.3 run over ~100k functions is a real cost/time item. Batch it, cache
  every response to disk keyed by function hash, and resume on failure.
### Phase 5: Packaging and caller-lift evaluation
**5a: Packaging.**
- Export to int8 ONNX (`export_onnx.py`).
- Build the `core/` library, the `hunt` CLI and the `hunt-mcp` server.
- Write the registry manifest.
- Measure that peak RAM, threads and idle unload meet the budget.
- **Started Dec 11 (harness v0, see `hunt/README.md`).** A `hunt` package at the repo root,
  rather than the `core/`, `cli/`, `mcp/` folders above (a top-level `mcp/` folder would shadow
  the MCP SDK):
  - `hunt/extract.py` (tree-sitter C/C++ functions), `hunt/models.py` (registry in
    `models/<name>/manifest.json`; weights from `HUNT_WEIGHTS_<VARIANT>` or the private HF repo;
    a percentile table per variant from its PrimeVul valid scores), `hunt/runtime.py` (lazy load,
    LoRA merged, idle unload, sqlite score cache), `hunt/scan.py`, `hunt/cli.py` (`hunt`),
    `hunt/mcp_server.py` (`hunt-mcp`: `memsafe_scan`, `memsafe_scan_code`, `hunt_models`).
  - Scores go through `score_model.py`'s `Scorer` (new `probs=True` option; default output
    unchanged), so they match the benchmark: max |Δ| vs stored valid scores 1.5e-5 (Qwen),
    4.4e-4 (encoder) on 60 functions.
  - Default variant `qwen-ctrl-s42`. Measured on 4 CPU cores: ~180 tok/s and ~4.4 GB peak RSS
    (encoder: ~1,100 tok/s, ~1.7 GB). The 1 GB budget is NOT met yet; int8 export is next.
  - Checked: MCP round trip over stdio (tools listed 0.7 s after launch, within OpenCode's 5 s
    default), `pip install -e .` entry points, HF download path, extractor tests.
- **Shrinking Qwen: int8 ONNX (pre-registered Dec 11, before any int8 score exists).**
  `qwen-ctrl-s42`, LoRA merged, exported to ONNX and quantized with ONNX Runtime dynamic int8
  (`qwen-ctrl-s42-int8`). Reference: the stored benchmark scores `qwen-ctrl-s42_secvul.npy`.
  - Primary: all 2,640 benchmark pairs, Δ length-balanced pair accuracy (int8 − reference),
    paired bootstrap. **Not degraded iff the 95% CI lower bound of Δ ≥ −0.01.**
  - Also required: benchmark ΔAUC CI lower bound ≥ −0.01, and peak RSS ≤ ~1.2 GB loaded.
  - Reported only: order flips, Spearman, |Δ score|, |Δ percentile|, 600 PrimeVul valid rows,
    load time, tok/s, file size.
  - If it fails: one retry quantizing MatMul only (embedding and score head kept fp32). If that
    fails too, fp32 stays the default; no further tuning against the benchmark.
  - Only a passing model becomes the harness default.
  - **Result: FAILED.** Δ length-balanced pair accuracy −0.055 [−0.081, −0.027] (ΔAUC −0.000
    [−0.005, +0.004] passes). 912 of 2,640 pairs flip order. The fp32 ONNX export matches the
    reference (max |Δ| 0.002 on 40 benchmark rows), so int8 is the cause: it pulls high scores
    down (0.83 → 0.14). The earlier 60-row check missed it because those rows scored low.
  - The MatMul-only retry fails the same check on PrimeVul **valid** (100 rows, 60 of them the
    highest-scored: median |Δ| 0.25 on those, against 0.23 for the first int8). So the cause is
    activation quantization (one int8 scale per tensor), not the embedding or head. Deviation:
    its benchmark run was skipped, since a pass was not plausible and fp32 stays default either
    way.
- **Shrinking Qwen, second method: weight-only int8 (pre-registered Dec 11, before any benchmark
  score of it exists).** A different method, not tuning of the first: linear-layer weights int8
  (ONNX Runtime MatMulNBits, symmetric, blocks of 128, fp32 compute), embedding fp16, score head
  fp32 (`export_onnx.py --scheme w8`, `model.w8.onnx`, 770 MB; variant `qwen-ctrl-s42-w8`).
  Chosen on PrimeVul valid only (the same 100 rows): max |Δ| 0.013 on the 60 highest-scored rows,
  against 0.036 for block-int8 compute (accuracy_level 4, faster) and 0.04 for a 4-bit embedding.
  - Same rule as above: benchmark Δ length-balanced pair accuracy CI lower bound ≥ −0.01, ΔAUC CI
    lower bound ≥ −0.01, peak RSS ≤ ~1.2 GB for a typical scan.
  - Reported only: as above, plus speed against fp32 ONNX (on the valid sample it is ~1.3× slower
    than fp32 ONNX: 129 s vs 97 s; the dynamic int8 took 44 s).
  - No retry. If it fails, fp32 stays the default.
  - **Result (Dec 12): FAILED, narrowly.** Δ length-balanced pair accuracy −0.0056
    [−0.0119, +0.0001] (lower bound below −0.01); ΔAUC +0.0002 [−0.0001, +0.0005] (passes);
    typical-scan RSS 1,145 MB (passes). 48 of 2,640 pairs flip; the loss is on buggy-longer pairs
    (0.560 → 0.549). fp32 stays the harness default; `qwen-ctrl-s42-w8` stays an opt-in variant.
    Scored on Kaggle CPU (3 shards), each checked against local scoring (max |Δ| < 1e-6).
    See `tasks/memsafe/reports/quantization.md`.
  - **Default runtime (Dec 12, user's choice):** `qwen-ctrl-s42-onnx`, the fp32 ONNX export of
    the same model (equivalence: max |Δ| 0.0010 on 200 benchmark rows, 1 near-tie flip), ~1.9 GB
    peak for a typical scan. ONNX variants download to plain files under `$HF_HOME/hunt/`
    (ONNX Runtime rejects the HF cache's symlinked weight file). The 1 GB budget is still not met.

**5b: Lift evaluation (the headline result).**
- On a held-out set of real buggy files (PrimeVul test functions in their original files), give
  a bigger model a fixed budget: "find memory bugs in this file". Compare:
  - (A) the bigger model alone;
  - (B) the bigger model with `memsafe`'s top-k hints;
  - (C) the bigger model with cppcheck's output (the control).
- Measure bugs found, false reports and tokens spent.
- **Show B > A and B > C with paired tests.** This directly tests "point it at what it wouldn't
  have found".

### Phase 6: Line-level localization (fills in `hint_lines`)
- **Labels:** lines changed by the PrimeVul/BigVul fix commit, and the recorded Juliet `FLAW` lines.
- **Model:** a token-classification head on the chosen encoder, with each line scored as the max
  over its tokens. Compare against attribution (integrated gradients) from the function classifier.
- **Metrics:** Top-1 / Top-5 line hit rate and IFA (initial false alarms: lines read before the
  first true bug line). Re-run 5b to see whether line hints add lift.
- **First result** ([`reports/line_hits.md`](tasks/memsafe/reports/line_hits.md)): the
  `--line-loss` token head of enc-sig-lines localises on PrimeVul test (Top-5 − random +0.126
  [+0.076, +0.177]) and beats gradient × input; it misses insertion-only fixes.

### Phase 7: Attacks
Reuse the old repo's methods in `scripts/attacks/`.
- **Evasion:** semantics-preserving rewrites such as renaming variables, adding dead code, swapping
  loop forms and splitting expressions.
- **Backdoor:** a poisoned trigger in training data, then try to detect it.
- **Defence:** normalise identifiers and strip comments before inference (the code version of
  `sanitize.py`).
- This matters more in a suite: an attacker who knows the hunter model is in use can write code
  shaped to hide from it.

## 3. Layout of this branch
```
core/            extract.py (tree-sitter) runtime.py (ONNX, lazy load/unload) schema.py
cli/hunt.py      mcp/server.py
models/memsafe/  manifest.json  (weights via HF Hub / release, not git)
tasks/memsafe/   scripts/ audit_vyber07.py audit_code_data.py prepare_data.py verify_splits.py
                          train_baseline.py run_static_analyzers.py train_encoder.py train_qwen.py
                          teacher_label_glm.py distill.py export_onnx.py eval_lift.py attacks/
                 data/ reports/ notebooks/ PLAN.md
shared/          compare_models.py threshold_sensitivity.py export_run_summary.py
core/languages/  c.py cpp.py objc.py rust.py go.py python.py java.py js.py php.py
tests/fixtures/  one buggy + fixed file per class (.c first; .rs / .go unsafe in v1.1)
```

## 4. Reuse from the `Spam-Or-Ham` branch
- **Copy almost unchanged:** `scripts/compare_models.py`, `scripts/threshold_sensitivity.py`,
  `scripts/export_run_summary.py`, `notebooks/_build_notebook.py`.
- **Port:** `scripts/train_qwen.py`, `scripts/train_baseline.py` (its threshold, bootstrap and
  metric code), `scripts/verify_splits.py`.
- **Use as patterns:** `scripts/audit_data.py`, `scripts/predict.py` (caching, reading the
  threshold from `metrics.json`) → `cli/hunt.py`, `scripts/attacks/*`, `scripts/sanitize.py`.

## 5. Verification
- Phase 1: the audit runs end to end and writes a go/no-go verdict with counts. Check the 50-row
  manual sample.
- `verify_splits.py` exits 0. A split corrupted on purpose must make it exit non-zero.
- Every `train_*.py --smoke` run finishes on a CPU in about a minute.
- The shortcut-control model scores ≫ the clean model on Juliet and ≈ or < on PrimeVul.
- `hunt memsafe tests/fixtures/` flags every buggy fixture above its fixed twin.
- `/usr/bin/time -v` shows peak RSS within budget. A load test confirms the model unloads after
  idle and respects `--threads`.
- `hunt-mcp` is registered in Claude Code, and a real session calls `memsafe_scan` and gets
  valid JSON.
- Every headline comparison, including the 5b lift, goes through the paired tests.

## 6. Risks
- Vyber07 is probably unusable for detection. The plan doesn't depend on it.
- The ceiling for real-code vulnerability detection is low. Lift over the caller (5b) may be the
  more convincing result than raw F1.
- Juliet is unlike real code, so it's for training only.
- There's little labeled memory-bug data for Rust/Go. Per-language CIs will be wide, and
  augmentation must be checked by compiling the code and running it under sanitizers.
- Context from a single function is limited. Bugs that span several functions are future work.
- Running the 5b evaluation with an API model costs tokens. Start with a ~100-file subset, or
  use a local LLM as the caller.
