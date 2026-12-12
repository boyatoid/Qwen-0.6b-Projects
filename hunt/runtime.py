"""Load a suite model lazily, score function texts with it, unload it when idle.

Scoring goes through `tasks/memsafe/scripts/score_model.py`'s `Scorer`, the same code that
produced every benchmark number, so a function gets the same score here as in the reports.
Scores are cached on disk by (variant, sha256 of the function text).
"""
import contextlib
import gc
import hashlib
import json
import os
import sqlite3
import sys
import threading
import time

from . import models

CACHE_PATH = os.environ.get("HUNT_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "hunt", "scores.sqlite"))


def pick_device(device="auto"):
    if device != "auto":
        return device
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"  # Apple MPS is untested with these models, so it is opt-in (--device mps)


class ScoreCache:
    def __init__(self, path=CACHE_PATH):
        self.ok = not os.environ.get("HUNT_NO_CACHE")
        if self.ok:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self.db = sqlite3.connect(path, check_same_thread=False)
            self.db.execute("CREATE TABLE IF NOT EXISTS s (k TEXT PRIMARY KEY, v TEXT)")
            self.lock = threading.Lock()

    @staticmethod
    def key(tag, text):
        return tag + ":" + hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()

    def get(self, keys):
        if not self.ok or not keys:
            return {}
        out = {}
        with self.lock:
            for i in range(0, len(keys), 500):
                ch = keys[i:i + 500]
                q = f"SELECT k, v FROM s WHERE k IN ({','.join('?' * len(ch))})"
                out.update({k: json.loads(v) for k, v in self.db.execute(q, ch)})
        return out

    def put(self, items):
        if self.ok and items:
            with self.lock, self.db:
                self.db.executemany("INSERT OR REPLACE INTO s VALUES (?, ?)",
                                    [(k, json.dumps(v)) for k, v in items.items()])


class Handle:
    """One model variant: loaded on first use, unloaded after `idle_s` seconds without use."""

    def __init__(self, name="memsafe", var=None, threads=4, device="auto", idle_s=300):
        self.name = name
        self.manifest, self.var, self.spec = models.variant(name, var)
        self.threads, self.device_req, self.idle_s = threads, device, idle_s
        self.tag = f"{name}/{self.var}@{self.spec.get('hf_revision') or 'main'}"
        self.ref = models.Reference(name, self.var)
        self.cache = ScoreCache()
        self.scorer, self.device, self.last = None, None, 0.0
        self.lock = threading.RLock()
        if idle_s and idle_s > 0:
            threading.Thread(target=self._reaper, daemon=True).start()

    def _reaper(self):
        while True:
            time.sleep(min(30, self.idle_s))
            with self.lock:
                if self.scorer is not None and time.time() - self.last > self.idle_s:
                    self.unload()

    def load(self):
        with self.lock:
            if self.scorer is None:
                _scripts_on_path()
                with contextlib.redirect_stdout(sys.stderr):  # stdout may be an MCP channel
                    if self.spec.get("runtime") == "onnx":
                        # ONNX variants run on CPU through ONNX Runtime, no PyTorch loaded at all
                        if self.device_req not in ("auto", "cpu"):
                            raise ValueError(
                                f"variant {self.var} runs on CPU only (ONNX); for --device "
                                f"{self.device_req} use the PyTorch variant: --variant qwen-ctrl-s42")
                        from score_model import OnnxScorer
                        self.device = "cpu (onnx)"
                        self.scorer = OnnxScorer(models.weights_dir(self.name, self.var),
                                                 self.spec["model_file"], threads=self.threads)
                        self.last = time.time()
                        return self.scorer
                    from score_model import Scorer
                    self.device = pick_device(self.device_req)
                    sc = Scorer(models.weights_dir(self.name, self.var), threads=self.threads,
                                device=self.device)
                    if hasattr(sc.model, "merge_and_unload"):
                        # fold the LoRA into the base: ~18% faster on CPU, scores equal to 1e-7
                        sc.model = sc.model.merge_and_unload()
                        gc.collect()
                    self.scorer = sc
            self.last = time.time()
            return self.scorer

    def unload(self):
        with self.lock:
            self.scorer = None
            gc.collect()
            torch = sys.modules.get("torch")  # never import it just to unload
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def score(self, texts):
        """{text: (p_vuln, class probs)} for each distinct text, from the cache where possible."""
        uniq = list(dict.fromkeys(texts))
        keys = {t: self.cache.key(self.tag, t) for t in uniq}
        hit = self.cache.get(list(keys.values()))
        out = {t: tuple(hit[keys[t]]) for t in uniq if keys[t] in hit}
        todo = [t for t in uniq if t not in out]
        if todo:
            with self.lock:
                sc = self.load()
                with contextlib.redirect_stdout(sys.stderr):
                    pv, P = sc.score([{"func": t} for t in todo], log_every=1e9, probs=True)
                self.last = time.time()
            new = {t: (float(p), [float(x) for x in pr]) for t, p, pr in zip(todo, pv, P)}
            self.cache.put({keys[t]: v for t, v in new.items()})
            out.update(new)
        return out


def _scripts_on_path():
    if models.SCRIPTS not in sys.path:
        sys.path.insert(0, models.SCRIPTS)
