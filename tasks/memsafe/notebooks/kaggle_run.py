#!/usr/bin/env python3
"""Push a notebook to Kaggle as a (private, GPU, internet-on) kernel, poll it, fetch its outputs.

Kaggle's public REST API, standard library only. Auth, first found:
  KAGGLE_API_TOKEN env var (Bearer), ~/.kaggle/kaggle.json (username/key),
  or nothing (an HTTPS proxy that injects the Authorization header).

  python3 tasks/memsafe/notebooks/kaggle_run.py push   --user U --slug memsafe-qwen-probe \
      --notebook tasks/memsafe/notebooks/memsafe_qwen_probe.ipynb
  python3 tasks/memsafe/notebooks/kaggle_run.py status --user U --slug memsafe-qwen-probe
  python3 tasks/memsafe/notebooks/kaggle_run.py output --user U --slug memsafe-qwen-probe --dest DIR

Data notebooks run on CPU (--cpu). Attach datasets to a training notebook with
--dataset U/memsafe-processed [--dataset U/memsafe-raw], and another notebook's
output (e.g. trained models) with --kernel U/<slug>.

A pushed version can sit in "queued" for hours, holding one of the account's 2 batch-GPU
slots ("Maximum batch GPU session count of 2 reached"). The API cannot cancel or restart
it; in the web UI, Edit then "Save & Run All" gets it going.
"""
import argparse
import base64
import json
import os
import sys
import urllib.parse
import urllib.request

API = "https://www.kaggle.com/api/v1"


def headers():
    h = {"Content-Type": "application/json", "User-Agent": "memsafe-kaggle-run"}
    if os.environ.get("KAGGLE_API_TOKEN"):
        h["Authorization"] = "Bearer " + os.environ["KAGGLE_API_TOKEN"]
    else:
        p = os.path.expanduser("~/.kaggle/kaggle.json")
        if os.path.exists(p):
            c = json.load(open(p))
            h["Authorization"] = "Basic " + base64.b64encode(f"{c['username']}:{c['key']}".encode()).decode()
    return h


def call(method, path, body=None, **q):
    url = API + path + ("?" + urllib.parse.urlencode(q) if q else "")
    req = urllib.request.Request(url, method=method, headers=headers(),
                                 data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(req) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"{method} {path}: HTTP {e.code}: {e.read().decode(errors='replace')[:2000]}")


def push(a):
    text = open(a.notebook, encoding="utf-8").read()
    body = {"slug": f"{a.user}/{a.slug}", "newTitle": a.title or a.slug, "text": text,
            "language": "python", "kernelType": "notebook", "isPrivate": not a.public,
            "enableGpu": not a.cpu, "enableTpu": False, "enableInternet": True,
            "datasetDataSources": a.dataset or [], "competitionDataSources": [], "kernelDataSources": a.kernel or [],
            "modelDataSources": [], "categoryIds": []}
    if a.machine_shape and not a.cpu:
        body["machineShape"] = a.machine_shape
    r = call("POST", "/kernels/push", body)
    print(json.dumps(r, indent=1))
    if r.get("error"):
        sys.exit(1)


def status(a):
    print(json.dumps(call("GET", "/kernels/status", userName=a.user, kernelSlug=a.slug), indent=1))


def output(a):
    os.makedirs(a.dest, exist_ok=True)
    tok, n = None, 0
    while True:
        q = {"userName": a.user, "kernelSlug": a.slug}
        if a.version:  # a specific version: the API's label is "v<N>"; default is the newest version
            q["versionLabel"] = a.version if str(a.version).startswith("v") else f"v{a.version}"
        if tok:
            q["pageToken"] = tok
        r = call("GET", "/kernels/output", **q)
        if r.get("log") and n == 0:
            with open(os.path.join(a.dest, "kernel.log"), "w") as f:
                f.write(r["log"])
        for fi in r.get("files") or []:
            name = fi["fileName"]
            if a.only and not any(s in name for s in a.only):
                continue
            dst = os.path.join(a.dest, name)
            os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
            with urllib.request.urlopen(fi["url"]) as src, open(dst, "wb") as f:
                while chunk := src.read(1 << 20):
                    f.write(chunk)
            n += 1
            print("  ", name)
        tok = r.get("nextPageToken")
        if not tok:
            break
    print(f"{n} files -> {a.dest}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("push", "status", "output"):
        p = sub.add_parser(name)
        p.add_argument("--user", required=True)
        p.add_argument("--slug", required=True)
        if name == "push":
            p.add_argument("--notebook", required=True)
            p.add_argument("--title")
            p.add_argument("--public", action="store_true")
            p.add_argument("--machine-shape", default="NvidiaTeslaT4")
            p.add_argument("--cpu", action="store_true", help="no accelerator (data notebooks)")
            p.add_argument("--dataset", action="append", metavar="OWNER/SLUG",
                           help="attach a Kaggle dataset (repeatable), mounted under /kaggle/input")
            p.add_argument("--kernel", action="append", metavar="OWNER/SLUG",
                           help="attach another notebook's output (repeatable), mounted under /kaggle/input")
        if name == "output":
            p.add_argument("--dest", required=True)
            p.add_argument("--only", nargs="*", help="download only files whose name contains one of these")
            p.add_argument("--version", help="version number (default: the newest version, even if it was "
                                             "cancelled; use this to fetch an older run's output)")
    a = ap.parse_args()
    {"push": push, "status": status, "output": output}[a.cmd](a)


if __name__ == "__main__":
    main()
