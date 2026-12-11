#!/usr/bin/env python3
"""Score any jsonl of functions with a saved model, on CPU, exactly as train_qwen.py scores them.

Same tokenisation (no special tokens), the same sliding windows (eval_windows: max_len minus the
wrapper tokens, stride from the run's config), the same encoder wrapping
(<s> <encoder-only> </s> code </s> for UniXcoder, [CLS] code [SEP] for ModernBERT/Ettin), and
P(vulnerable) = 1 - P(safe), max-pooled over windows. max_len / stride / arch come from the
run's metrics.json (run.config), so every model is scored with the settings it was trained with.

  * encoder: <run>/model/ holds the whole fine-tuned model
  * decoder: <run>/adapter/ holds the LoRA adapter + score head; the base is read from
    adapter_config.json (Qwen/Qwen3-0.6B)

Used by line_hits.py (token head) and for the second pair benchmark.

  python3 tasks/memsafe/scripts/score_model.py --run <dl>/enc-pv --data <file.jsonl> --out s.npy
  python3 tasks/memsafe/scripts/score_model.py --run <dl>/qwen-pv --data valid.jsonl --limit 500
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from classes import CLASSES  # noqa: E402
from train_qwen import eval_windows  # noqa: E402

SAFE = CLASSES.index("safe")


def run_config(run):
    with open(os.path.join(run, "metrics.json")) as f:
        d = json.load(f)
    return next(iter(d.values()))["run"]["config"]


class Scorer:
    """A saved run, loaded once for scoring (and, with token_head.pt, for per-token logits)."""

    def __init__(self, run, threads=4, eval_tokens=8192, device="cpu"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.set_num_threads(threads)
        self.torch = torch
        self.dev = device
        # on a GPU, score() runs under the autocast train_qwen.py scored with (fp16 on a T4,
        # bf16 from compute capability 8); the line-hint methods stay in fp32
        self.amp = None
        if device.startswith("cuda"):
            self.amp = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        c = run_config(run)
        self.enc = c.get("arch") == "encoder"
        self.max_len, self.stride, self.eval_tokens = c["max_len"], c["stride"], eval_tokens
        if self.enc:
            d = os.path.join(run, "model")
            self.tok = AutoTokenizer.from_pretrained(d)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                d, dtype=torch.float32, attn_implementation="sdpa")
        else:
            from peft import PeftModel
            d = os.path.join(run, "adapter")
            with open(os.path.join(d, "adapter_config.json")) as f:
                base = json.load(f)["base_model_name_or_path"]
            self.tok = AutoTokenizer.from_pretrained(d)
            m = AutoModelForSequenceClassification.from_pretrained(
                base, num_labels=len(CLASSES), dtype=torch.float32, attn_implementation="sdpa")
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            m.config.pad_token_id = self.tok.pad_token_id
            self.model = PeftModel.from_pretrained(m, d)
        self.tok.padding_side = "right"
        self.model.to(device)
        self.model.eval()
        self.pre, self.post = [], []
        if self.enc:  # the same wrapper train_qwen.py builds
            self.pre = [self.tok.cls_token_id]
            mode = self.tok.convert_tokens_to_ids("<encoder-only>")
            if mode is not None and mode != self.tok.unk_token_id:
                self.pre += [mode, self.tok.sep_token_id]
            self.post = [self.tok.sep_token_id]
        self.LW = self.max_len - len(self.pre) - len(self.post)
        self.head = None
        hp = os.path.join(d, "token_head.pt")
        if os.path.exists(hp):
            h = torch.load(hp, map_location="cpu")
            self.head = torch.nn.Linear(h["hidden_size"], 1)
            self.head.load_state_dict(h["state"])
            self.head.to(device)
            self.head_offset = h["offset"]
            assert self.head_offset == len(self.pre), (self.head_offset, self.pre)

    def windows(self, ids):
        """[(start, window ids)] exactly as eval_windows cuts them."""
        ws = eval_windows(ids, self.LW, self.stride)
        if len(ws) == 1:
            return [(0, ws[0])]
        starts = list(range(0, len(ids) - self.LW + 1, self.stride))
        if starts[-1] != len(ids) - self.LW:
            starts.append(len(ids) - self.LW)
        return list(zip(starts, ws))

    def batch(self, seqs):
        torch = self.torch
        seqs = [self.pre + s + self.post for s in seqs]
        n, ml = len(seqs), max(len(s) for s in seqs)
        x = torch.full((n, ml), self.tok.pad_token_id, dtype=torch.long)
        m = torch.zeros((n, ml), dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s)
            m[i, :len(s)] = 1
        return x.to(self.dev), m.to(self.dev)

    def no_grad(self):
        return self.torch.inference_mode()

    def class_probs(self, x, m):
        """Softmax over the classes, as a numpy array [batch, n_classes]."""
        return self.torch.softmax(self.logits(x, m), -1).cpu().numpy()

    def logits(self, x, m):
        """Class logits (float32 torch tensor) for one padded batch."""
        if self.amp:
            with self.torch.autocast("cuda", dtype=self.amp):
                return self.model(input_ids=x, attention_mask=m).logits.float()
        return self.model(input_ids=x, attention_mask=m).logits.float()

    def encode(self, texts):
        return self.tok(texts, add_special_tokens=False)["input_ids"]

    def score(self, rows, log_every=60, what="", probs=False):
        """P(vulnerable) per row, max over windows (train_qwen.score). With probs=True also
        returns each row's class distribution at its max window (where train_qwen.score reads
        the bug type)."""
        wins = []
        for i0 in range(0, len(rows), 2000):
            ch = rows[i0:i0 + 2000]
            for j, ids in enumerate(self.encode([r["func"] for r in ch])):
                wins += [(i0 + j, w) for _, w in self.windows(ids)]
        wins.sort(key=lambda t: len(t[1]))
        pv = np.full(len(rows), -1.0)
        P = np.zeros((len(rows), len(CLASSES))) if probs else None
        extra = len(self.pre) + len(self.post)
        tot = sum(len(w) for _, w in wins)
        done, t0, last, i = 0, time.time(), time.time(), 0
        with self.no_grad():
            while i < len(wins):
                j = i + 1
                while j < len(wins) and (len(wins[j][1]) + extra) * (j + 1 - i) <= self.eval_tokens:
                    j += 1
                x, m = self.batch([w for _, w in wins[i:j]])
                pr = self.class_probs(x, m)
                for (ri, _), p in zip(wins[i:j], pr):
                    if P is not None and 1.0 - p[SAFE] > pv[ri]:
                        P[ri] = p
                    pv[ri] = max(pv[ri], 1.0 - p[SAFE])
                done += sum(len(w) for _, w in wins[i:j])
                i = j
                if time.time() - last > log_every:
                    el = time.time() - t0
                    print(f"  scoring {what}: {done / tot:.0%} ({done / el:,.0f} tok/s, "
                          f"ETA {el * (tot - done) / max(1, done) / 60:.1f} min)", flush=True)
                    last = time.time()
        return (pv, P) if probs else pv

    def token_logits(self, text):
        """Per-token head logits for one function (max over overlapping windows), with the
        character span of every token. Needs token_head.pt."""
        torch = self.torch
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        out = np.full(len(ids), -np.inf)
        with torch.inference_mode():
            for s, w in self.windows(ids):
                x, m = self.batch([w])
                h = self.model(input_ids=x, attention_mask=m, output_hidden_states=True).hidden_states[-1]
                lg = self.head(h.float())[0, self.head_offset:self.head_offset + len(w), 0].cpu().numpy()
                out[s:s + len(w)] = np.maximum(out[s:s + len(w)], lg)
        return out, offs

    def grad_x_input(self, text):
        """Gradient x input saliency of P(vulnerable) per token (max |.| over windows)."""
        torch = self.torch
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        out = np.zeros(len(ids))
        emb = self.model.get_input_embeddings()
        for s, w in self.windows(ids):
            x, m = self.batch([w])
            e = emb(x).detach().requires_grad_(True)
            p = torch.softmax(self.model(inputs_embeds=e, attention_mask=m).logits.float(), -1)[0]
            (1.0 - p[SAFE]).backward()
            g = (e.grad * e).sum(-1)[0, len(self.pre):len(self.pre) + len(w)].abs().detach().cpu().numpy()
            out[s:s + len(w)] = np.maximum(out[s:s + len(w)], g)
            self.model.zero_grad(set_to_none=True)
        return out, offs


class OnnxScorer(Scorer):
    """A run exported by export_onnx.py, scored with ONNX Runtime on CPU, without PyTorch.

    Windows and max-pooling are Scorer's own code; the forward pass, batching and softmax are
    numpy. eval_tokens=1 (the default) scores one window per call: dynamic int8 quantizes each
    call's activations with one scale, so batching windows together (padding included) would make
    a function's score depend on its neighbours. One at a time, a score depends only on the text.
    """

    def __init__(self, export_dir, model_file="model.int8.onnx", threads=4, eval_tokens=1):
        from tokenizers import Tokenizer
        with open(os.path.join(export_dir, "export.json")) as f:
            e = json.load(f)
        self.enc = e["arch"] == "encoder"
        self.max_len, self.stride, self.eval_tokens = e["max_len"], e["stride"], eval_tokens
        self.tk = Tokenizer.from_file(os.path.join(export_dir, "tokenizer.json"))
        self.pad_id = e["pad_token_id"]
        self.pre, self.post = e["pre"], e["post"]
        self.LW = self.max_len - len(self.pre) - len(self.post)
        self.head, self.dev = None, "cpu"
        self.session = self.open_session(os.path.join(export_dir, model_file), threads)

    @staticmethod
    def open_session(path, threads):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        o.inter_op_num_threads = 1
        o.enable_cpu_mem_arena = False  # give activation memory back after each window
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])

    def encode(self, texts):
        return [e.ids for e in self.tk.encode_batch(texts, add_special_tokens=False)]

    def no_grad(self):
        import contextlib
        return contextlib.nullcontext()

    def batch(self, seqs):
        seqs = [self.pre + s + self.post for s in seqs]
        ml = max(len(s) for s in seqs)
        x = np.full((len(seqs), ml), self.pad_id, dtype=np.int64)
        m = np.zeros((len(seqs), ml), dtype=np.int64)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = s
            m[i, :len(s)] = 1
        return x, m

    def class_probs(self, x, m):
        lg = self.session.run(["logits"], {"input_ids": x, "attention_mask": m})[0].astype(np.float32)
        e = np.exp(lg - lg.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a downloaded run folder (metrics.json + model/ or adapter/), "
                    "or with --onnx an export_onnx.py folder")
    ap.add_argument("--onnx", default=None, metavar="FILE",
                    help="score with ONNX Runtime: the model file inside --run (e.g. model.int8.onnx)")
    ap.add_argument("--data", required=True, help="jsonl with a 'func' field per row")
    ap.add_argument("--limit", type=int, default=None, help="first N rows only")
    ap.add_argument("--pairs-first", action="store_true",
                    help="with --limit: take every paired row first, then the rest in file order")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval-tokens", type=int, default=8192)
    ap.add_argument("--device", default="cpu", help="cpu, cuda, cuda:0, ...")
    ap.add_argument("--chunk", type=int, default=400, help="rows per saved chunk (resume after a restart)")
    ap.add_argument("--out", required=True, help=".npy of P(vulnerable), one per row (float32)")
    a = ap.parse_args()

    with open(a.data, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    idx = np.arange(len(rows))
    if a.limit:
        if a.pairs_first:
            pi = [i for i, r in enumerate(rows) if r.get("pair_id")]
            idx = np.array(pi + [i for i, r in enumerate(rows) if not r.get("pair_id")])
        idx = np.sort(idx[:a.limit])
    t0 = time.time()
    # resumable: rows are scored in chunks, each saved as <out>.part<k>.npy; a restart skips the
    # chunks already on disk. Max-pooling is per row; chunking only changes batch padding (float
    # rounding, max |diff| 1.2e-7 measured on 120 valid rows).
    sub = [rows[i] for i in idx]
    starts = list(range(0, len(sub), a.chunk)) or [0]
    part = lambda k: f"{a.out[:-4] if a.out.endswith('.npy') else a.out}.part{k}.npy"
    sc = None
    for k, s0 in enumerate(starts):
        if os.path.exists(part(k)):
            continue
        if sc is None:
            sc = (OnnxScorer(a.run, a.onnx, a.threads) if a.onnx
                  else Scorer(a.run, a.threads, a.eval_tokens, a.device))
        ch = sub[s0:s0 + a.chunk]
        np.save(part(k), sc.score(ch, what=f"{os.path.basename(a.run.rstrip('/'))} chunk {k + 1}/{len(starts)}")
                .astype(np.float32))
        print(f"  chunk {k + 1}/{len(starts)} saved ({(time.time() - t0) / 60:.1f} min)", flush=True)
    s = np.concatenate([np.load(part(k)) for k in range(len(starts))])
    assert len(s) == len(sub) and (s >= 0).all(), "missing or unscored rows"
    np.save(a.out, s.astype(np.float32))
    for k in range(len(starts)):
        os.remove(part(k))
    if a.limit:
        np.save(a.out.replace(".npy", "_idx.npy"), idx)
    print(f"scored {len(idx)} rows in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
