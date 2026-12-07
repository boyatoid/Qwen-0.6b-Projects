#!/usr/bin/env python3
"""Phase 4 encoder tier: microsoft/unixcoder-base (125M) as a 6-class memory-bug classifier.

The "how small can it go" comparison for Qwen3-0.6B. It runs train_qwen.py's loop with
--arch encoder, so sampling (pairs in one micro-batch, fresh negatives each epoch, capped
Juliet), the CE + pair loss, windowing (diff-centred for pairs, sliding + max-pool at eval),
best-epoch selection and metrics.evaluate() are identical: the two tiers differ only in the
model, and their scores feed the same compare_models.py paired tests.

What differs from the Qwen run:
  * full fine-tune (all 125M weights), lr 2e-5, no LoRA, no gradient checkpointing
  * windows of 1024 positions: <s> <encoder-only> </s> + 1020 code tokens + </s>
    (UniXcoder's encoder-only input format; max_position_embeddings is 1026)
  * the padding mask is always passed (bidirectional attention)
  * <out>/<tag>/model/ holds the whole fine-tuned model

Every default below can be overridden on the command line (later flags win).

  python3 tasks/memsafe/scripts/train_encoder.py --smoke              # CPU check, ~2 min
  python3 tasks/memsafe/scripts/train_encoder.py --tag enc-pv
  python3 tasks/memsafe/scripts/train_encoder.py --train primevul+juliet --tag enc-pv-juliet
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_qwen  # noqa: E402

ENCODER_DEFAULTS = [
    "--arch", "encoder",
    "--model", "microsoft/unixcoder-base",
    "--lr", "2e-5",
    "--max-len", "1024",
    "--stride", "896",
    # conservative: with the mask, SDPA may use its math kernel on a T4, which stores full
    # (n, 12, L, L) attention per layer for backward (~3.6 GiB at 8 x 1024). No probe needed.
    "--tokens-per-batch", "8192",
    "--eval-tokens-per-batch", "32768",
]

if __name__ == "__main__":
    sys.argv = sys.argv[:1] + ENCODER_DEFAULTS + sys.argv[1:]
    train_qwen.main()
