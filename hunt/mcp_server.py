"""hunt-mcp: the suite models as MCP tools, over stdio, for Claude Code, OpenCode or any MCP client.

Tools:
  memsafe_scan(path, top_k, min_percentile, functions)  score the functions in a file or directory
  memsafe_scan_code(code, filename, top_k)              score source text that is not on disk
  hunt_models()                                         installed models and their test results

The model loads on the first call (about 10-20 s on CPU) and unloads after --idle seconds
without a call, so it holds no memory while the agent works on something else.

  hunt-mcp [--variant enc-bal-ctrl-s42] [--threads 4] [--device auto] [--idle 300]
"""
import argparse
import os
import sys

import anyio

from . import models
from .runtime import Handle
from .scan import scan

INSTRUCTIONS = (
    "Local specialist models that point you at code worth a closer look. memsafe ranks C/C++ "
    "functions by how likely they are to hold a memory-safety bug (out-of-bounds access, use "
    "after free, double free, NULL dereference, integer overflow into a memory error). Use it to "
    "decide which functions to read first in unfamiliar C/C++ code, then read them yourself: it "
    "is a ranking aid with modest accuracy, not a bug detector. Pass absolute paths.")


def build(variant=None, threads=4, device="auto", idle=300):
    from mcp.server.mcpserver import MCPServer
    srv = MCPServer("hunt", instructions=INSTRUCTIONS)
    h = Handle("memsafe", variant, threads=threads, device=device, idle_s=idle)
    lock = anyio.Lock()

    async def run(**kw):
        async with lock:  # one scoring job at a time; the model is not shared across threads
            return await anyio.to_thread.run_sync(lambda: scan(h, **kw))

    @srv.tool()
    async def memsafe_scan(path: str, top_k: int = 10, min_percentile: float = 0.0,
                           functions: list[str] | None = None) -> dict:
        """Rank the C/C++ functions in a file or directory by memory-safety risk.

        path: absolute path to a .c/.cc/.cpp/.h/.hpp file or a directory (searched recursively).
        top_k: how many of the highest-scoring functions to return (0 = all).
        min_percentile: only return functions at or above this percentile (e.g. 95).
        functions: optional function names to score (others are skipped).

        Each finding has file, function, lines [start, end], percentile (share of real-world
        functions that scored lower), bug_type (the most likely kind if it is buggy) and
        type_probs. Treat a high percentile as "read this function carefully", not as proof.
        """
        return await run(paths=[path], top_k=top_k, min_percentile=min_percentile, functions=functions)

    @srv.tool()
    async def memsafe_scan_code(code: str, filename: str = "snippet.c", top_k: int = 10) -> dict:
        """Rank the functions in C/C++ source text that is not saved to disk (for example a
        function you are about to write or a patch's new version). filename's extension picks
        the language (.c for C, .cpp/.h for C++). Same output as memsafe_scan."""
        return await run(code=code, filename=filename, top_k=top_k)

    @srv.tool()
    async def hunt_models() -> dict:
        """The installed suite models: languages, labels, the variant in use, and how each
        variant scored in testing (pair accuracy on a held-out benchmark, recall at a budget)."""
        out = {}
        for name in models.available():
            m = models.manifest(name)
            out[name] = {"task": m["task"], "languages": m["languages"], "labels": m["label_meaning"],
                         "in_use": h.var if name == "memsafe" else m["default"],
                         "variants": {v: {"description": s["description"], "results": s.get("results")}
                                      for v, s in m["variants"].items()}}
        return out

    return srv


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hunt-mcp", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default=os.environ.get("HUNT_VARIANT"))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("HUNT_THREADS", 4)))
    ap.add_argument("--device", default=os.environ.get("HUNT_DEVICE", "auto"))
    ap.add_argument("--idle", type=int, default=int(os.environ.get("HUNT_IDLE", 300)),
                    help="unload the model after this many idle seconds (0 = never)")
    ap.add_argument("--nice", type=int, default=10)
    a = ap.parse_args(argv if argv is not None else sys.argv[1:])
    if a.nice:
        os.nice(a.nice)
    build(a.variant, a.threads, a.device, a.idle).run("stdio")


if __name__ == "__main__":
    main()
