"""Start hunt-mcp over stdio the way Claude Code / OpenCode do, list its tools, call them.

  python3 tests/mcp_roundtrip.py [--variant enc-bal-ctrl-s42]
Exits non-zero if a tool is missing or a result is not the expected JSON.
"""
import argparse
import json
import os
import sys
import time

import anyio
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "tests", "fixtures", "memsafe")


async def main(variant):
    args = ["-m", "hunt.mcp_server", "--idle", "0"] + (["--variant", variant] if variant else [])
    p = StdioServerParameters(command=sys.executable, args=args, cwd=ROOT, env=dict(os.environ))
    async with stdio_client(p) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        tools = {t.name for t in (await s.list_tools()).tools}
        assert {"memsafe_scan", "memsafe_scan_code", "hunt_models"} <= tools, tools
        t = time.time()
        res = await s.call_tool("memsafe_scan", {"path": FIX, "top_k": 0}, read_timeout_seconds=900)
        assert not res.is_error, res
        d = res.structured_content or json.loads(res.content[0].text)
        assert d["scanned_functions"] == 10 and len(d["findings"]) == 10, d
        order = {(os.path.basename(os.path.dirname(f["file"])), os.path.basename(f["file"])): f["p_vuln"]
                 for f in d["findings"]}
        wins = sum(order[("bad", k)] > order[("good", k)] for (side, k) in order if side == "bad")
        print(f"memsafe_scan: {d['model']}, {d['scanned_functions']} functions, "
              f"{time.time() - t:.1f}s; buggy above fixed in {wins}/5 pairs")
        code = open(os.path.join(FIX, "bad", "uaf.c")).read()
        res = await s.call_tool("memsafe_scan_code", {"code": code, "filename": "x.c"})
        d2 = res.structured_content or json.loads(res.content[0].text)
        assert d2["findings"][0]["function"] == "close_conn", d2
        res = await s.call_tool("hunt_models", {})
        assert not res.is_error
        print("memsafe_scan_code and hunt_models: ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant")
    anyio.run(main, ap.parse_args().variant)
