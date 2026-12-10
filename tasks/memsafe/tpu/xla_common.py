"""Fixed-shape batching shared by the TPU backup scripts (score_xla.py, train_xla.py).

XLA compiles one program per distinct input shape. Every batch is therefore padded to one of a
few lengths (buckets) and to a fixed number of rows for that length, so a whole run compiles a
handful of programs instead of one per batch.
"""


def make_buckets(requested, max_len):
    """Sorted padded lengths: the requested ones below max_len, plus max_len itself."""
    return sorted({b for b in requested if b < max_len} | {max_len})


def bucket_of(n, buckets):
    """Smallest bucket that holds n tokens."""
    for b in buckets:
        if n <= b:
            return b
    raise ValueError(f"{n} tokens exceed the largest bucket {buckets[-1]}")


def rows_for(L, tokens, min_rows=1):
    """Rows in a batch of length L under a token budget."""
    return max(min_rows, tokens // L)


def plan_eval(wins, buckets, extra, tokens):
    """[(L, [(row, ids)])]: windows grouped by bucket, cut into batches of rows_for(L) windows.
    Deterministic, so every process of a multi-core run derives the same plan."""
    by = {}
    for ri, w in wins:
        by.setdefault(bucket_of(len(w) + extra, buckets), []).append((ri, w))
    out = []
    for L in buckets:
        ws = sorted(by.get(L, []), key=lambda t: len(t[1]))
        R = rows_for(L, tokens)
        out += [(L, ws[k:k + R]) for k in range(0, len(ws), R)]
    return out


def fixed_batch(torch, seqs, L, R, pad_id, pre=(), post=()):
    """(R, L) input ids and attention mask on the host. Rows beyond len(seqs) are copies of the
    first sequence (fillers): callers drop their outputs or give them zero loss weight."""
    seqs = [list(pre) + list(s) + list(post) for s in seqs]
    assert seqs and len(seqs) <= R, (len(seqs), R)
    seqs += [seqs[0]] * (R - len(seqs))
    x = torch.full((R, L), pad_id, dtype=torch.long)
    m = torch.zeros((R, L), dtype=torch.long)
    for i, s in enumerate(seqs):
        assert len(s) <= L, (len(s), L)
        x[i, :len(s)] = torch.tensor(s)
        m[i, :len(s)] = 1
    return x, m


def compile_count():
    """Programs XLA has compiled in this process so far (None if the metric is unavailable)."""
    try:
        import torch_xla.debug.metrics as met
        d = met.metric_data("CompileTime")
        return d[0] if d else 0
    except Exception:
        return None
