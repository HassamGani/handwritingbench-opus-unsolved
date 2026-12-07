"""Stdio MCP server the `claude -p` host starts for claude_cli. It only lists the canvas tools and forwards each
call over a unix socket to the hwbench process, which owns the browser."""

import json
import socket
import sys

_xy = {"x": {"type": "number"}, "y": {"type": "number"}}
TOOLS = [
    {"name": n, "description": d,
     "inputSchema": {"type": "object", "properties": p, "required": list(p), "additionalProperties": False}}
    for n, d, p in [
        ("screenshot", "Take a screenshot.", {}),
        ("mouse_move", "Move the mouse to (x, y). If the left button is held down, this draws.", _xy),
        ("left_mouse_down", "Press and hold the left mouse button at the current position.", {}),
        ("left_mouse_up", "Release the left mouse button.", {}),
        ("left_click", "Click the left mouse button at (x, y).", _xy),
        ("left_click_drag", "Press at the first point, move through the rest in order, release at the last.",
         {"path": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                   "minItems": 2}}),
        ("key", "Press a key or combination, e.g. Enter or Control+z.", {"text": {"type": "string"}}),
        ("type", "Type text.", {"text": {"type": "string"}}),
    ]
]


def main(path: str):
    conn = socket.socket(socket.AF_UNIX)
    conn.connect(path)
    f = conn.makefile("rw")
    for line in sys.stdin:
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "id" not in req:
            continue
        m, rid = req.get("method"), req["id"]
        if m == "initialize":
            res = {"protocolVersion": req["params"].get("protocolVersion", "2025-06-18"),
                   "capabilities": {"tools": {}}, "serverInfo": {"name": "canvas", "version": "1"}}
        elif m == "tools/list":
            res = {"tools": TOOLS}
        elif m == "tools/call":
            p = req["params"]
            f.write(json.dumps({"name": p["name"], "args": p.get("arguments") or {}}) + "\n")
            f.flush()
            r = json.loads(f.readline())
            if "image" in r:
                content = [{"type": "image", "data": r["image"], "mimeType": "image/png"}]
            else:
                content = [{"type": "text", "text": r["text"]}]
            res = {"content": content, "isError": bool(r.get("error"))}
        elif m == "ping":
            res = {}
        else:
            print(json.dumps({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": m}}), flush=True)
            continue
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
