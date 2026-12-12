"""Model registry: which suite models exist, where their weights come from, and how to read
their scores.

Each suite model has a folder `models/<name>/` with `manifest.json`. A manifest lists one or more
variants (trained runs); one is the default. A variant's weights are found, in order:
  1. `$HUNT_WEIGHTS_<VARIANT>` (dashes as underscores, upper case): a local run folder,
  2. the Hugging Face repo named in the manifest (private repos need `hf auth login`),
     downloaded once into the normal HF cache.
A run folder is what the trainer wrote: `metrics.json` plus `adapter/` (Qwen LoRA) or `model/`.

Raw P(vulnerable) is not a probability anyone should read literally: training used about two
safe functions per vulnerable one, while real code has far fewer bugs. So every variant ships a
reference table (`<variant>.reference.json`): its scores on the 23,562 PrimeVul validation
functions. A finding's `percentile` says how many real-world C/C++ functions scored lower.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
SCRIPTS = os.path.join(ROOT, "tasks", "memsafe", "scripts")


def _check_checkout():
    if not os.path.isdir(MODELS_DIR) or not os.path.isdir(SCRIPTS):
        raise RuntimeError("hunt runs from a checkout of the repo: install it with `pip install -e .` "
                           f"from the repo root (looked for {MODELS_DIR} and {SCRIPTS})")


def manifest(name):
    _check_checkout()
    with open(os.path.join(MODELS_DIR, name, "manifest.json")) as f:
        return json.load(f)


def available():
    _check_checkout()
    return sorted(d for d in os.listdir(MODELS_DIR)
                  if os.path.exists(os.path.join(MODELS_DIR, d, "manifest.json")))


def variant(name, var=None):
    m = manifest(name)
    var = var or m["default"]
    if var not in m["variants"]:
        raise KeyError(f"{name} has no variant {var!r}; known: {sorted(m['variants'])}")
    return m, var, m["variants"][var]


def weights_dir(name, var=None):
    """A local run folder for the variant, downloading it from the HF repo if needed."""
    _, var, v = variant(name, var)
    env = "HUNT_WEIGHTS_" + var.upper().replace("-", "_")
    if os.environ.get(env):
        return os.environ[env]
    from huggingface_hub import snapshot_download
    kw = {}
    if v.get("runtime") == "onnx":
        # The HF cache stores files as symlinks into blobs/, and ONNX Runtime refuses external
        # weight files (model.onnx.data) that resolve outside the model's folder. ONNX variants
        # therefore get real files in a folder of their own.
        from huggingface_hub import constants
        kw["local_dir"] = os.path.join(constants.HF_HOME, "hunt", name, var)
    snap = snapshot_download(v["hf_repo"], revision=v.get("hf_revision"),
                             allow_patterns=[f"{v['hf_path']}/{p}" for p in v["files"]], **kw)
    return os.path.join(snap, v["hf_path"])


class Reference:
    """Percentile of a raw score among the variant's scores on PrimeVul validation."""

    def __init__(self, name, var=None):
        _, var, v = variant(name, var)
        with open(os.path.join(MODELS_DIR, name, v["reference"])) as f:
            d = json.load(f)
        self.q = d["quantiles"]  # score at 0.0%, 0.1%, ..., 100.0%
        self.n = d["n"]

    def percentile(self, s):
        import bisect
        k = bisect.bisect_right(self.q, s)  # quantile points at or below s
        return round(100.0 * max(0, k - 1) / (len(self.q) - 1), 1)


def build_reference(scores_npy, out_json, source):
    """Write the 1,001-point quantile table for a variant from its validation scores."""
    import numpy as np
    s = np.load(scores_npy).astype(float)
    assert (s >= 0).all(), "unscored rows (-1) in the reference scores"
    q = np.quantile(s, np.linspace(0, 1, 1001)).tolist()
    with open(out_json, "w") as f:
        json.dump({"source": source, "n": int(len(s)), "quantiles": [float(f"{x:.6g}") for x in q]}, f)
        f.write("\n")
