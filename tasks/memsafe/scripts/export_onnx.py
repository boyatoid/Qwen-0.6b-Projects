#!/usr/bin/env python3
"""Export a trained run to ONNX and quantize it to int8, for the hunt harness.

Steps:
  1. load the run with score_model.Scorer, fold the LoRA into the base (decoder runs);
  2. export input_ids, attention_mask -> logits [batch, n_classes] with dynamic batch and length;
  3. check the fp32 ONNX against PyTorch on --check-n PrimeVul valid functions (P(vulnerable),
     max |diff| <= 1e-4), or stop;
  4. shrink it, by --scheme:
     w8 (default): weight-only int8 for every linear layer (ONNX Runtime MatMulNBits, symmetric,
        blocks of 128, fp32 compute), embedding table stored fp16, score head kept fp32
        -> model.w8.onnx;
     dynamic: ONNX Runtime dynamic int8 (weights int8 per channel, activations quantized per
        tensor on the fly; --matmul-only keeps the embedding and score head fp32)
        -> model.int8.onnx. Failed the benchmark check (reports/quantization.md): Qwen's
        activation outliers make one int8 scale per tensor too coarse.
Writes <out>/model.onnx (+ .data), the shrunk model, the tokenizer files and export.json.

  python3 tasks/memsafe/scripts/export_onnx.py --run <run dir> --out <dir>
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from score_model import OnnxScorer, Scorer, run_config  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_meta(out, upd):
    p = os.path.join(out, "export.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    d.update(upd)
    with open(p, "w") as f:
        json.dump(d, f, indent=1)
        f.write("\n")


EXTERNAL_ABOVE = 1.8e9  # bytes of weights above which model.w8.onnx keeps them in model.w8.onnx.data


def head_nodes(out):
    """Names of the MatMul nodes that map hidden -> n_classes (the score head)."""
    import onnx
    g = onnx.load(os.path.join(out, "model.onnx"), load_external_data=False).graph
    dims = {i.name: list(i.dims) for i in g.initializer}
    n = json.load(open(os.path.join(out, "export.json")))["n_classes"]
    keep = [x.name for x in g.node if x.op_type == "MatMul" and dims.get(x.input[1], [0])[-1] == n]
    assert len(keep) == 1, keep
    return keep


def quantize_w8(out):
    """Weight-only int8 linears (fp32 compute), fp16 embedding, fp32 score head -> model.w8.onnx."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from onnxruntime.quantization import QuantFormat
    from onnxruntime.quantization import matmul_nbits_quantizer as MNB
    q = os.path.join(out, "model.w8.onnx")
    t = time.time()
    m = onnx.load(os.path.join(out, "model.onnx"))
    cfg = MNB.DefaultWeightOnlyQuantConfig(block_size=128, is_symmetric=True, bits=8, op_types_to_quantize=("MatMul",),
                                           quant_format=QuantFormat.QOperator)
    qz = MNB.MatMulNBitsQuantizer(m, bits=8, block_size=128, is_symmetric=True, nodes_to_exclude=head_nodes(out),
                                  op_types_to_quantize=("MatMul",), algo_config=cfg)
    qz.process()
    m = qz.model.model
    # embedding table to fp16 (ORT's block-quantized Gather is 4-bit only), cast back to fp32 after the lookup
    g = m.graph
    emb = [n for n in g.node if n.op_type == "Gather" and any(i.name == n.input[0] and len(i.dims) == 2
                                                               for i in g.initializer)]
    assert len(emb) == 1, [n.name for n in emb]
    emb = emb[0]
    init = next(i for i in g.initializer if i.name == emb.input[0])
    w16 = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name)
    g.initializer.remove(init)
    g.initializer.append(w16)
    o = emb.output[0]
    emb.output[0] = o + "_fp16"
    g.node.insert(list(g.node).index(emb) + 1,
                  helper.make_node("Cast", [o + "_fp16"], [o], to=TensorProto.FLOAT, name="embedding_to_fp32"))
    # a protobuf file can't pass 2 GB: larger models (1.7B) keep their weights in model.w8.onnx.data
    big = sum(len(i.raw_data) for i in g.initializer) > EXTERNAL_ABOVE
    if big:
        onnx.save(m, q, save_as_external_data=True, all_tensors_to_one_file=True,
                  location="model.w8.onnx.data", size_threshold=1024)
    else:
        onnx.save(m, q)
    files = [q] + ([q + ".data"] if big else [])
    print(f"quantized in {time.time() - t:.0f}s: {sum(os.path.getsize(f) for f in files) / 1e6:.0f} MB", flush=True)
    write_meta(out, {"quantization_w8": "weight-only int8 MatMulNBits (symmetric, block 128, fp32 compute); "
                                        "embedding fp16; score head fp32",
                     **{f"{os.path.basename(f)}_sha256": sha256(f) for f in files}})


def quantize(out, matmul_only):
    """fp32 model.onnx -> model.int8.onnx (run in a process that holds no PyTorch model)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    q = os.path.join(out, "model.int8.onnx")
    keep = head_nodes(out) if matmul_only else []  # --matmul-only also keeps the score head fp32
    t = time.time()
    quantize_dynamic(os.path.join(out, "model.onnx"), q, weight_type=QuantType.QInt8, per_channel=True,
                     op_types_to_quantize=["MatMul"] if matmul_only else ["MatMul", "Gather"],
                     nodes_to_exclude=keep, use_external_data_format=False)
    print(f"quantized in {time.time() - t:.0f}s: {os.path.getsize(q) / 1e6:.0f} MB; fp32 kept: {keep}", flush=True)
    write_meta(out, {"quantization": "dynamic int8, per channel, " + (
                         "MatMul only; embedding and score head kept fp32" if matmul_only else "MatMul+Gather"),
                     "model.int8.onnx_sha256": sha256(q)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-data", default=os.path.join(HERE, "..", "data", "processed", "primevul", "valid.jsonl"))
    ap.add_argument("--check-n", type=int, default=50)
    ap.add_argument("--scheme", default="w8", choices=["w8", "dynamic"])
    ap.add_argument("--matmul-only", action="store_true",
                    help="--scheme dynamic: do not quantize the embedding (Gather) or the score head")
    ap.add_argument("--opset", type=int, default=18)
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"],
                    help="attention implementation traced into the graph (eager: fewer large buffers)")
    ap.add_argument("--quantize-only", action="store_true", help="re-quantize an existing <out>/model.onnx")
    a = ap.parse_args()
    if a.quantize_only:
        quantize_w8(a.out) if a.scheme == "w8" else quantize(a.out, a.matmul_only)
        return
    import torch
    os.makedirs(a.out, exist_ok=True)

    sc = Scorer(a.run, threads=4)
    if hasattr(sc.model, "merge_and_unload"):
        sc.model = sc.model.merge_and_unload()
    sc.model.eval()
    sc.model.config.use_cache = False
    if a.attn != "sdpa":
        sc.model.set_attn_implementation(a.attn)

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    x, m = sc.batch([list(range(100, 140)), list(range(200, 230))])  # two rows, right-padded
    fp32 = os.path.join(a.out, "model.onnx")
    t = time.time()
    B, L = torch.export.Dim("batch"), torch.export.Dim("seq", max=sc.max_len)
    torch.onnx.export(Wrap(sc.model), (x, m), fp32, dynamo=True, opset_version=a.opset,
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_shapes={"input_ids": {0: B, 1: L}, "attention_mask": {0: B, 1: L}},
                      external_data=True)
    print(f"exported fp32 ONNX in {time.time() - t:.0f}s", flush=True)

    # check fp32 ONNX == PyTorch on real functions, through the same windowing code
    rows = []
    with open(a.check_data) as f:
        for _, line in zip(range(a.check_n), f):
            rows.append(json.loads(line))
    ref = sc.score(rows, log_every=1e9)
    sc.tok.save_pretrained(a.out)
    c = run_config(a.run)
    write_meta(a.out, {"source_run": os.path.basename(os.path.normpath(a.run)), "arch": c.get("arch"),
                       "max_len": sc.max_len, "stride": sc.stride, "pre": sc.pre, "post": sc.post,
                       "pad_token_id": sc.tok.pad_token_id, "n_classes": int(sc.model.config.num_labels),
                       "attn": a.attn, "opset": a.opset})
    got = OnnxScorer(a.out, model_file="model.onnx").score(rows, log_every=1e9)
    d = float(np.abs(got - ref).max())
    print(f"fp32 ONNX vs PyTorch on {len(rows)} functions: max |dP| = {d:.2e}", flush=True)
    if d > 1e-4:
        sys.exit("fp32 ONNX does not match PyTorch; not quantizing")

    write_meta(a.out, {"fp32_check_max_abs_diff": d, "check_n": len(rows)})
    # quantize in a fresh process: this one still holds the PyTorch model (OOM on a 15 GB box)
    import subprocess
    subprocess.run([sys.executable, os.path.abspath(__file__), "--run", a.run, "--out", a.out, "--quantize-only",
                    "--scheme", a.scheme] + (["--matmul-only"] if a.matmul_only else []), check=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
