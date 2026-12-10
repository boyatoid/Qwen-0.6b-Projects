#!/usr/bin/env python3
"""Push a notebook to Kaggle on a TPU VM; status and output as notebooks/kaggle_run.py does.

The GPU helper (notebooks/kaggle_run.py) is unchanged; this reuses its API calls and only
changes the accelerator. Kaggle picks its default TPU type unless --machine-shape names one.

  python3 tasks/memsafe/tpu/kaggle_tpu.py push --user U --slug memsafe-tpu-probe \\
      --notebook tasks/memsafe/tpu/memsafe_tpu_probe.ipynb \\
      --dataset U/memsafe-combined-jmps --kernel U/memsafe-encoder --kernel U/memsafe-qwen
  python3 tasks/memsafe/tpu/kaggle_tpu.py status --user U --slug memsafe-tpu-probe
  python3 tasks/memsafe/tpu/kaggle_tpu.py output --user U --slug memsafe-tpu-probe --dest DIR
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "notebooks"))
import kaggle_run as K  # noqa: E402


def push(a):
    text = open(a.notebook, encoding="utf-8").read()
    body = {"slug": f"{a.user}/{a.slug}", "newTitle": a.title or a.slug, "text": text,
            "language": "python", "kernelType": "notebook", "isPrivate": True,
            "enableGpu": False, "enableTpu": True, "enableInternet": True,
            "datasetDataSources": a.dataset or [], "competitionDataSources": [], "kernelDataSources": a.kernel or [],
            "modelDataSources": [], "categoryIds": []}
    if a.machine_shape:
        body["machineShape"] = a.machine_shape
    r = K.call("POST", "/kernels/push", body)
    print(json.dumps(r, indent=1))
    if r.get("error"):
        sys.exit(1)


def main():
    if len(sys.argv) < 2 or sys.argv[1] != "push":
        K.main()  # status / output: identical to the GPU helper
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["push"])
    ap.add_argument("--user", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--notebook", required=True)
    ap.add_argument("--title", default=None)
    ap.add_argument("--dataset", action="append", metavar="OWNER/SLUG")
    ap.add_argument("--kernel", action="append", metavar="OWNER/SLUG")
    ap.add_argument("--machine-shape", default=None, help="a Kaggle TPU machine shape; default: Kaggle's")
    push(ap.parse_args())


if __name__ == "__main__":
    main()
