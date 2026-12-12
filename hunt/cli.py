"""hunt: run a suite model over source files from the command line.

  hunt scan src/parser.c                     # top 10 functions as JSON
  hunt scan src/ --top-k 20 --format text    # a directory, as a readable table
  hunt scan x.c --function parse_hdr         # one function
  hunt scan x.c --variant enc-bal-ctrl-s42   # the faster encoder
  hunt models                                # what is installed
  hunt fetch                                 # download the default weights now
  hunt mcp                                   # the MCP server (same as hunt-mcp)
"""
import argparse
import json
import os
import sys

from . import models


def _scan(a):
    from .runtime import Handle
    from .scan import scan
    if a.nice:
        os.nice(a.nice)
    h = Handle(a.model, a.variant, threads=a.threads, device=a.device, idle_s=0)
    r = scan(h, paths=a.paths, top_k=a.top_k, min_percentile=a.min_percentile,
             functions=a.function or None)
    if a.format == "json":
        print(json.dumps(r, indent=1))
        return
    print(f"{r['model']}: {r['scanned_functions']} functions in {r['scanned_files']} files, "
          f"{r['elapsed_ms'] / 1000:.1f}s on {r['device']}")
    for f in r["findings"]:
        print(f"  {f['percentile']:5.1f}%  {f['bug_type']:<12} {os.path.relpath(f['file'])}:"
              f"{f['lines'][0]}-{f['lines'][1]}  {f['function']}")
    for s in r["skipped"]:
        print(f"  skipped {s['path']}: {s['reason']}", file=sys.stderr)
    print(r["note"], file=sys.stderr)


def _models(a):
    for name in models.available():
        m = models.manifest(name)
        print(f"{name}: {m['task']} Languages: {', '.join(m['languages'])}")
        for v, spec in m["variants"].items():
            star = "*" if v == m["default"] else " "
            print(f"  {star} {v}: {spec['description']}")


def _fetch(a):
    print(models.weights_dir(a.model, a.variant))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hunt", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", help="score the functions in files or directories")
    s.add_argument("paths", nargs="+")
    s.add_argument("--model", default="memsafe")
    s.add_argument("--variant", default=None, help="default: the manifest's default")
    s.add_argument("--top-k", type=int, default=10, help="0 = every function")
    s.add_argument("--min-percentile", type=float, default=0.0)
    s.add_argument("--function", action="append", help="only this function (repeatable)")
    s.add_argument("--format", choices=["json", "text"], default="json")
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--device", default="auto", help="auto (CUDA if present, else CPU; ONNX variants always CPU), cpu, cuda, mps")
    s.add_argument("--nice", type=int, default=10, help="lower this process's CPU priority (0 = off)")
    s.set_defaults(fn=_scan)
    m = sub.add_parser("models", help="list installed models")
    m.set_defaults(fn=_models)
    f = sub.add_parser("fetch", help="download a model's weights into the HF cache")
    f.add_argument("--model", default="memsafe")
    f.add_argument("--variant", default=None)
    f.set_defaults(fn=_fetch)
    p = sub.add_parser("mcp", help="run the MCP server on stdio")
    p.set_defaults(fn=lambda a: __import__("hunt.mcp_server", fromlist=["main"]).main([]))
    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except ValueError as e:  # e.g. a GPU asked of a CPU-only (ONNX) variant
        sys.exit(f"hunt: {e}")


if __name__ == "__main__":
    main()
