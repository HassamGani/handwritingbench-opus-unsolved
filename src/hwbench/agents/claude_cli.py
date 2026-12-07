"""Claude through the local `claude` executable in headless mode (`claude -p`), on the subscription it is signed in to.

The host gets no built-in tools, only the canvas tools from cli_bridge (an MCP server it starts), and our system
prompt. Tools mirror the chat adapter's; a screenshot comes back as the screenshot tool's result, as with the
native computer tool. The host runs the agent loop itself, so the turn budget is its --max-turns.
"""

import base64
import json
import os
import selectors
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ..env import SCREEN

SYSTEM = (f"You are controlling a computer with the canvas tools. The screen is {SCREEN[0]}x{SCREEN[1]} pixels; "
          f"coordinates are screen pixels with (0, 0) at the top left and ({SCREEN[0]}, {SCREEN[1]}) at the bottom "
          "right. Complete the task shown to you using only the mouse and keyboard. Take a screenshot whenever you "
          "want to see the screen.")
FLAGS = ["--tools", "", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands", "--no-chrome",
         "--allowedTools", "mcp__canvas"]
ENV_KEEP = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE")


class LimitHit(Exception):
    pass


class ClaudeCLIAgent:
    name = "claude_cli"

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", max_turns: int = 40,
                 max_actions: int = 800, timeout_s: float = 1800, limit_wait_s: float = 300, limit_for_s: float = 4 * 3600):
        self.model, self.effort = model, effort
        self.max_turns, self.max_actions, self.timeout_s = max_turns, max_actions, timeout_s
        self.limit_wait_s, self.limit_for_s = limit_wait_s, limit_for_s
        self.exe = shutil.which("claude") or str(Path.home() / ".local/bin/claude")
        self.info = {}
        self._host = None

    def _env(self):
        env = {k: os.environ[k] for k in ENV_KEEP if k in os.environ}
        env["PATH"] = f"{Path.home()}/.local/bin:" + env.get("PATH", "/usr/bin:/bin")
        env.update(TMPDIR="/tmp", CLAUDE_CODE_DISABLE_CLAUDE_MDS="1", CLAUDE_CODE_DISABLE_AUTO_MEMORY="1",
                   CLAUDE_CODE_DISABLE_ATTACHMENTS="1")
        return env

    def config(self) -> dict:
        if self._host is None:
            v = subprocess.run([self.exe, "--version"], capture_output=True, text=True, env=self._env())
            self._host = v.stdout.strip()
        return {"model": self.model, "effort": self.effort, "thinking": "host default", "host": self._host,
                "tools": "mcp", "max_turns": self.max_turns, "max_actions": self.max_actions}

    def _do(self, env, name, a):
        if name == "screenshot":
            return {"image": base64.b64encode(env.screenshot()).decode()}
        if self.n_actions >= self.max_actions:
            return {"text": "Not executed: action budget exhausted.", "error": True}
        if name == "mouse_move":
            env.mouse_move(a["x"], a["y"])
        elif name == "left_mouse_down":
            env.mouse_down()
        elif name == "left_mouse_up":
            env.mouse_up()
        elif name == "left_click":
            env.left_click(a["x"], a["y"])
        elif name == "left_click_drag":
            pts = a["path"]
            env.mouse_move(*pts[0])
            env.mouse_down()
            for p in pts[1:]:
                env.mouse_move(*p)
            env.mouse_up()
        elif name == "key":
            env.key(a["text"])
        elif name == "type":
            env.type(a["text"])
        else:
            raise ValueError(f"unknown tool {name}")
        self.n_actions += 1
        return {"text": "OK"}

    def _once(self, env, task):
        self.n_actions, stop, turns, usage, result = 0, None, 0, {}, {}
        tmp = tempfile.mkdtemp(dir="/tmp", prefix="hwcli")
        sock_path = os.path.join(tmp, "s")
        srv = socket.socket(socket.AF_UNIX)
        srv.bind(sock_path)
        srv.listen(1)
        cfg = {"mcpServers": {"canvas": {"command": sys.executable, "args": ["-m", "hwbench.agents.cli_bridge", sock_path],
                                         "env": {"PYTHONPATH": str(Path(__file__).resolve().parents[2])}}}}
        cmd = [self.exe, "-p", "--model", self.model, "--effort", self.effort, "--system-prompt", SYSTEM,
               "--mcp-config", json.dumps(cfg), *FLAGS, "--max-turns", str(self.max_turns),
               "--input-format", "stream-json", "--output-format", "stream-json", "--verbose"]
        work = os.path.join(tmp, "w")
        os.mkdir(work)
        p = subprocess.Popen(cmd, cwd=work, env=self._env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True)
        first = {"type": "user", "message": {"role": "user", "content": [
            {"type": "text", "text": task["prompt"]},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.b64encode(env.screenshot()).decode()}}]}}
        p.stdin.write(json.dumps(first) + "\n")
        p.stdin.close()
        sel = selectors.DefaultSelector()
        sel.register(srv, selectors.EVENT_READ, "accept")
        sel.register(p.stdout, selectors.EVENT_READ, "host")
        conn_f, t0, limited, seen = None, time.time(), False, set()
        try:
            while p.poll() is None or conn_f:
                if time.time() - t0 > self.timeout_s:
                    stop = "timeout"
                    break
                ev = sel.select(timeout=5)
                eof = False
                for key, _ in ev:
                    if key.data == "accept":
                        c, _ = srv.accept()
                        conn_f = c.makefile("rw")
                        sel.register(c, selectors.EVENT_READ, "call")
                    elif key.data == "call":
                        line = conn_f.readline()
                        if not line:
                            sel.unregister(key.fileobj)
                            conn_f = None
                            continue
                        req = json.loads(line)
                        try:
                            r = self._do(env, req["name"], req["args"])
                        except Exception as e:  # bad arguments go back to the model
                            r = {"text": f"Error: {e}", "error": True}
                        conn_f.write(json.dumps(r) + "\n")
                        conn_f.flush()
                        if env.export().get("done"):
                            stop = "done_clicked"
                    else:
                        line = p.stdout.readline()
                        if not line:
                            sel.unregister(p.stdout)
                            eof = True
                            continue
                        try:
                            e = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if e.get("type") == "assistant":
                            m = e.get("message") or {}
                            if m.get("id") not in seen:
                                seen.add(m.get("id"))
                                turns += 1
                                for k, v in (m.get("usage") or {}).items():
                                    if isinstance(v, int):
                                        usage[k] = usage.get(k, 0) + v
                        elif e.get("type") == "rate_limit_event" and (e.get("rate_limit_info") or {}).get("status") == "rejected":
                            limited = True
                        elif e.get("type") == "result":
                            result = e
                if stop in ("done_clicked", "timeout") or (eof and p.poll() is not None):
                    break
        finally:
            if p.poll() is None:
                p.kill()
            p.wait()
            srv.close()
            shutil.rmtree(tmp, ignore_errors=True)
        text = str(result.get("result") or "")
        if limited or (result.get("is_error") and "limit" in text.lower()):
            raise LimitHit(text[-300:])
        if stop is None:
            stop = result.get("subtype") or "host_exit"
            if result.get("is_error") and stop == "success":
                stop = "error"
            if stop not in ("success", "error_max_turns") and self.n_actions == 0:
                raise RuntimeError(f"host ended with {stop}: {text[-300:]}")
        return {"stop": stop, "turns": turns, "actions": self.n_actions,
                "usage": {k: usage.get(k, 0) for k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                                                       "cache_creation_input_tokens")},
                "cost_usd": result.get("total_cost_usd"), "wall_s": round(time.time() - t0, 1)}

    def run(self, env, task, seed=0):
        waited = 0.0
        while True:
            try:
                self.info = self._once(env, task)
                return
            except LimitHit as e:
                # usage limit: wait it out and redo the trial from a clean canvas
                if waited >= self.limit_for_s:
                    raise RuntimeError(f"usage limit, waited {waited:.0f}s: {e}")
                print(f"usage limit, waiting {self.limit_wait_s:.0f}s", flush=True)
                time.sleep(self.limit_wait_s)
                waited += self.limit_wait_s
                env.reset(task)
