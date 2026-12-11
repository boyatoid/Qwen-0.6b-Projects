# Sec-Suite

A suite of **small specialist bug-hunting models** that a bigger model (Claude, a local
LLM agent) calls locally, through a CLI or an MCP server, to point it at bugs it wouldn't
have found on its own. Each model does one task extremely well. Usually only one is loaded
at a time, and each is light enough not to slow anything else on the machine.

**See [PLAN.md](PLAN.md) for the full plan.**

**Use it from an agent:** [hunt/README.md](hunt/README.md) sets up the `hunt-mcp` server for
Claude Code or OpenCode (and the `hunt` command line).

## Models

| Model | Task | Languages | Status |
|---|---|---|---|
| `memsafe` | Flags functions with memory-safety bugs (OOB, use-after-free, double free, NULL deref, integer overflow) | C, C++, ObjC; Rust/Go `unsafe` in v1.1 | Training (Phase 4) |

Future candidates: injection in web code, crypto misuse, race/TOCTOU, unsafe
deserialisation, secrets.

## Status (memsafe)
- [x] Phase 1: data forensics
  - [Vyber07](tasks/memsafe/reports/vyber07_audit.md): **no-go**, 0 labeled functions.
  - [PrimeVul + Juliet](tasks/memsafe/reports/code_data_audit.md): usable with fixes.
    - A popular PrimeVul mirror has **every label inverted**.
    - **Length alone scores AUC 0.824.**
    - 14% of Juliet rows are undecidable.
- [x] Phase 2: [cleaning and leak-free splits](tasks/memsafe/reports/data_splits.md)
  - Deterministic, and verified by `verify_splits.py`.
  - Juliet is rebuilt from the NIST original, because the Hugging Face mirror lost its good
    functions.
  - 21% of Juliet functions are undecidable and dropped.
- [x] Phase 3: [baselines](tasks/memsafe/reports/baselines.md)
  - TF-IDF: AUC 0.838. Length alone: 0.810. Static analysers: near chance.
  - **No baseline beats chance on buggy-vs-fixed pairs.** That's the bar for Qwen.
- [ ] Phase 4: Qwen3-0.6B (on Kaggle) and a ~125M encoder; more languages; GLM 5.3 distillation if needed
  - In progress:
    - [Qwen3-0.6B](tasks/memsafe/reports/qwen.md) done (LoRA r=32, 2 epochs, ~10 h on Kaggle).
      - Test pair accuracy is 0.642 [0.583, 0.702], +0.16 over TF-IDF.
      - It ties TF-IDF and length on AUC (0.824) but loses to TF-IDF on AP.
      - It is **not significantly better than the 125M encoder on anything**, at about 10× the
        cost. Its AUC gain was within seed noise ([`signal.md`](tasks/memsafe/reports/signal.md)).
      - Juliet doesn't help on real code, and its shortcuts don't leak into it.
      - Seven runs on four base models land at 0.56–0.66 pair accuracy, so the training signal
        is the bottleneck.
    - [Score ensemble](tasks/memsafe/reports/ensemble.md) (model + TF-IDF, weight fit on
      validation AP).
      - The rule gives the model only 5% weight.
      - Result: TF-IDF plus a nudge. AUC +0.005 and recall@5% +0.03 (both significant), AP
        unchanged, pair accuracy back to chance.
    - [Training-signal experiments](tasks/memsafe/reports/signal.md) on UniXcoder (matched
      negatives, identifier renaming, a line-level loss, all three, and a reseeded control).
      - **No intervention is a demonstrated improvement.** The pre-registered pick (all
        three, raw test pair accuracy 0.704) is mostly an inverse-length shortcut, with AUC
        0.24.
      - Matched negatives give the most consistent buggy-vs-fixed signal but wreck population
        ranking.
      - **Seed noise is ±0.04 AUC**, so Qwen's AUC edge over the encoder is noise. Qwen ties
        the reseeded encoder on everything.
      - **Raw pair accuracy is shortcut-prone**: "the shorter side is buggy" scores 0.879.
        `metrics.py` now also reports length-balanced pair accuracy.
    - [Mixed negatives](tasks/memsafe/reports/mixed.md) (half matched, half random) vs
      control, 2 seeds each, judged on length-balanced pair accuracy (the new bar 1):
      **no help by the pre-registered rule.** The pooled pair gain only just clears zero
      (+0.070 [+0.003, +0.143]) and AUC falls by 0.09. Mixing takes away the length cue
      without adding bug signal.
    - [SecVulEval pair benchmark](tasks/memsafe/reports/secvul_bench.md): 2,640 independent
      memory-bug pairs (599 with the buggy side longer, against PrimeVul test's 24).
      - **Every fine-tuned model passes bar 1 on it** (length-balanced 0.53–0.61); TF-IDF
        does not.
      - Mixed negatives' PrimeVul gain does not replicate (+0.000 ± 0.018).
      - Model order barely agrees with PrimeVul test, so this benchmark is the reference for
        buggy-vs-fixed comparisons now.
    - [Line hits](tasks/memsafe/reports/line_hits.md): the line-loss token head points at
      fixed lines better than chance (test Top-5 0.40 vs 0.28 random) and better than
      gradient attribution, but not at missing checks.
    - [More training pairs](tasks/memsafe/reports/megavul.md) (PrimeVul + MegaVul, 5,256
      pairs vs 1,881; 2 seeds): **no help by the pre-registered rule** (benchmark pooled
      +0.001 [−0.019, +0.023]). Half of PrimeVul is worse (−0.025 [−0.045, −0.005]), so the
      curve rises to PrimeVul's size, then goes flat. Only PrimeVul + the cleanly labelled
      MegaVul pairs were tried next (see below); they don't help either.
    - [Synthetic bug pairs](tasks/memsafe/reports/mutations.md): one bug injected into real
      code by 11 mutators; 9,924 pairs, length direction balanced, 45/50 hand-checked as clear
      bugs. TF-IDF trained on them alone scores 0.588 on the benchmark (post hoc).
    - [Synthetic-bug curriculum and clean MegaVul pairs](tasks/memsafe/reports/mutation_job.md)
      (2 seeds each): **neither helps by the pre-registered rule.**
      - Curriculum: +0.012 [−0.007, +0.030] (both seeds gain).
      - Clean MegaVul: −0.001.
      - The curriculum models tie TF-IDF trained on the synthetic bugs alone.
      - Models trained only on real pairs get off-by-one loop bounds backwards; the
        curriculum models catch them.
    - [GLM 5.3 as a teacher](tasks/memsafe/reports/glm53.md) (low reasoning, one call per
      function, all 2,640 benchmark pairs, $3.33): **0.558 [0.540, 0.577], below our
      encoders and Qwen (about 0.60)**, so no distillation from it. It ranks functions a little
      better (AUC +0.03) but often scores a bug and its fix the same.
    - [Blend with the synthetic-bug TF-IDF](tasks/memsafe/reports/combine.md) (equal-weight
      rank average, CPU only): Qwen + it scores **0.624 [0.600, 0.646]**, the best on the
      benchmark so far (+0.023 over Qwen alone).
      - The gain is all on projects never trained on.
      - It hurts whole-repo ranking (PrimeVul AUC 0.82 → 0.73), so it's for re-checking
        candidates, not for ranking.
    - [Qwen synthetic-bug curriculum vs a plain control](tasks/memsafe/reports/qwen_mutation.md)
      (one seed each): **the curriculum does not help Qwen either** (−0.013 [−0.038, +0.013]).
      - The plain Qwen control scores **0.621 [0.598, 0.643]**, the best single model so far.
      - Over two plain runs each, Qwen beats the encoder by +0.031 [+0.009, +0.055] (post hoc).
      - The blend gain above doesn't replicate on the new Qwen run.
    - [Two-stage scoring](tasks/memsafe/reports/two_stage.md) (TF-IDF ranks, a model re-orders
      the top slice): no help.
    - [Encoder tier](tasks/memsafe/reports/encoder.md) (UniXcoder 125M) done.
      - Test pair accuracy is 0.60 [0.54, 0.66]: **the first model to beat chance on
        buggy-vs-fixed pairs**.
      - It loses to TF-IDF on AUC/AP. Most of TF-IDF's AP comes from function names that were
        vulnerable in train ("repeat offenders").
      - Newer bases (ModernBERT-base, Ettin-150m) did no better on pairs than UniXcoder.
    - Data comes from private Kaggle datasets that are verified against `MANIFEST.json`.
    - The setup fixes and probe numbers are in `PLAN.md`, Phase 4.
- [ ] Phase 5: packaging (CLI + MCP) and the caller-lift evaluation
- [ ] Phase 6: line-level hints (first check done: the token head localises, see Line hits above)
- [ ] Phase 7: attacks and defences

## Lineage
This builds on the method and tooling of the spam/ham project on the
[`Spam-Or-Ham`](../../tree/Spam-Or-Ham) branch: paired significance tests, threshold
sensitivity, the Qwen LoRA training loop, and the attack/defence experiments.
