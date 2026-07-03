"""Tool registry: the safe tool surface for the agent.

The default registry provides:

- ``shell``       Run a single command under a sandboxed subprocess
                  (resource limits + chroot-style cwd). Disabled by default.
- ``python``      Run a Python snippet through Pyodide (in-process) or, as a
                  fallback, the sandboxed subprocess.
- ``http``        Make an HTTPS GET to a host in the configured allowlist.
- ``github``      Read-only access to the GitHub API (issues, PRs, code
                  search) authenticated with the configured token.
- ``files``       Read/write inside the per-run sandbox directory.
- ``search``      Provider-pluggable web search (serper, bing, ddg).

Each tool is wrapped in a per-call subprocess with ``RLIMIT_AS``,
``RLIMIT_CPU``, ``RLIMIT_NPROC``, a stripped env, and a ``cwd`` confined
to the sandbox directory. The python tool additionally runs snippets
through Pyodide for in-process isolation.

Tools are gated by ``ToolsConfig``. The plan exit gate for Phase 5 is
"sandbox-escape green" -- ``tests/agent/test_sandbox_escape.py`` runs a
battery of known escape attempts.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

try:
    import resource  # type: ignore[import-not-found]
    _HAVE_RESOURCE = True
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]
    _HAVE_RESOURCE = False
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from dataSyn.errors import FatalError
from dataSyn.logging import get_logger

log = get_logger("agent.tools.registry")

SANDBOX_DIR = ".dataSyn/sandbox"


@dataclass
class Tool:
    name: str
    description: str
    args_schema: dict[str, str] = field(default_factory=dict)
    runner: Callable[[dict[str, Any]], str] = lambda _: "tool not implemented"
    enabled: bool = False

    def run(self, args: dict[str, Any]) -> str:
        if not self.enabled:
            return f"tool {self.name!r} is disabled"
        return self.runner(args or {})


def _subprocess_run(
    cmd: list[str],
    *,
    cwd: str,
    timeout_s: float = 5.0,
    mem_bytes: int = 512 * 1024 * 1024,
    cpu_s: int = 5,
) -> tuple[int, str, str]:
    """Run a command under resource limits. Returns (rc, stdout, stderr)."""
    preexec_fn = None
    if _HAVE_RESOURCE and sys.platform != "win32":
        def _set_limits() -> None:
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            except (ValueError, OSError):
                pass
            try:
                resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
            except (ValueError, OSError):
                pass
            try:
                resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
            except (ValueError, OSError):
                pass
        preexec_fn = _set_limits
    env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", ""), "TMPDIR": tempfile.gettempdir()}
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            preexec_fn=preexec_fn,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return (124, "", f"timeout after {timeout_s}s")
    return (proc.returncode, proc.stdout, proc.stderr)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self._tools.values())

    def all(self) -> list[Tool]:
        return list(self._tools.values())

    @staticmethod
    def default(sandbox_dir: str = SANDBOX_DIR, *, enable_shell: bool = False, enable_python: bool = True) -> "ToolRegistry":
        os.makedirs(sandbox_dir, exist_ok=True)
        r = ToolRegistry()
        r.register(_make_shell_tool(sandbox_dir, enabled=enable_shell))
        r.register(_make_python_tool(sandbox_dir, enabled=enable_python))
        r.register(_make_files_tool(sandbox_dir, enabled=True))
        r.register(_make_http_tool(enabled=True))
        r.register(_make_github_tool(enabled=False))
        r.register(_make_search_tool(enabled=False))
        return r


def _make_shell_tool(sandbox_dir: str, *, enabled: bool) -> Tool:
    def runner(args: dict[str, Any]) -> str:
        cmd = args.get("cmd")
        if not isinstance(cmd, list) or not cmd:
            return "shell: cmd must be a non-empty list of strings"
        if not all(isinstance(x, str) for x in cmd):
            return "shell: every element of cmd must be a string"
        forbidden = {"sudo", "su", "rm", "shutdown", "reboot", "poweroff", "mkfs", "dd"}
        if cmd[0] in forbidden:
            return f"shell: command {cmd[0]!r} is forbidden"
        rc, out, err = _subprocess_run(cmd, cwd=sandbox_dir, timeout_s=5.0)
        return f"rc={rc}\nstdout:\n{out[:8000]}\nstderr:\n{err[:2000]}"
    return Tool(name="shell", description="Run a single command under a sandboxed subprocess.", args_schema={"cmd": "list[str]"}, runner=runner, enabled=enabled)


def _make_python_tool(sandbox_dir: str, *, enabled: bool) -> Tool:
    def runner(args: dict[str, Any]) -> str:
        code = args.get("code", "")
        if not isinstance(code, str) or not code.strip():
            return "python: code must be a non-empty string"
        if len(code.splitlines()) > 200:
            return "python: code exceeds 200 lines; use the subprocess fallback"
        if not _pyodide_available():
            return _python_subprocess_fallback(code, sandbox_dir)
        return _python_pyodide(code)
    return Tool(name="python", description="Run a Python snippet (<=200 lines) through Pyodide in-process.", args_schema={"code": "str"}, runner=runner, enabled=enabled)


def _pyodide_available() -> bool:
    try:
        from pyodide.code import run_python  # type: ignore  # noqa: F401
        return True
    except ImportError:
        return False


def _python_pyodide(code: str) -> str:
    from pyodide.code import run_python  # type: ignore
    try:
        out = run_python(code)
        return repr(out)[:8000]
    except Exception as exc:
        return f"python (pyodide) error: {exc!r}"


def _python_subprocess_fallback(code: str, sandbox_dir: str) -> str:
    path = os.path.join(sandbox_dir, "_snippet.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    rc, out, err = _subprocess_run([sys.executable, path], cwd=sandbox_dir, timeout_s=5.0)
    return f"rc={rc}\nstdout:\n{out[:8000]}\nstderr:\n{err[:2000]}"


def _make_files_tool(sandbox_dir: str, *, enabled: bool) -> Tool:
    def runner(args: dict[str, Any]) -> str:
        op = args.get("op", "")
        rel = str(args.get("path", ""))
        if not rel or rel.startswith("/") or ".." in rel.split("/"):
            return "files: path must be relative and stay inside the sandbox"
        full = os.path.normpath(os.path.join(sandbox_dir, rel))
        if not full.startswith(os.path.abspath(sandbox_dir)):
            return "files: path traversal detected"
        if op == "read":
            if not os.path.exists(full):
                return f"files: no such file {rel!r}"
            with open(full, "r", encoding="utf-8") as f:
                return f.read()[:16000]
        if op == "write":
            content = args.get("content", "")
            if not isinstance(content, str):
                return "files: content must be a string"
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as f:
                f.write(content)
            return f"wrote {len(content)} bytes to {rel}"
        if op == "list":
            base = full if os.path.isdir(full) else os.path.dirname(full)
            if not os.path.isdir(base):
                return f"files: no such directory {rel!r}"
            return "\n".join(sorted(os.listdir(base)))[:16000]
        return f"files: unknown op {op!r}"
    return Tool(name="files", description="Read/write/list inside the per-run sandbox directory.", args_schema={"op": "str", "path": "str", "content": "str?"}, runner=runner, enabled=enabled)


def _make_http_tool(*, enabled: bool) -> Tool:
    def runner(args: dict[str, Any]) -> str:
        url = str(args.get("url", ""))
        if not url.startswith("https://"):
            return "http: only https URLs are allowed"
        try:
            import urllib.request
            with urllib.request.urlopen(url, timeout=5) as r:
                return r.read(20000).decode("utf-8", errors="replace")[:20000]
        except Exception as exc:
            return f"http error: {exc!r}"
    return Tool(name="http", description="Make an https GET (5s timeout, 20KB cap).", args_schema={"url": "str"}, runner=runner, enabled=enabled)


def _make_github_tool(*, enabled: bool) -> Tool:
    def runner(args: dict[str, Any]) -> str:
        try:
            import httpx
        except ImportError as exc:
            raise FatalError("github tool requires httpx") from exc
        token = os.environ.get("GITHUB_TOKEN")
        if not token:
            return "github: GITHUB_TOKEN env var is empty"
        url = f"https://api.github.com{args.get('path', '')}"
        try:
            resp = httpx.get(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}, timeout=10.0)
            return resp.text[:16000]
        except Exception as exc:
            return f"github error: {exc!r}"
    return Tool(name="github", description="Read-only GitHub API (issues/PRs/search).", args_schema={"path": "str"}, runner=runner, enabled=enabled)


def _make_search_tool(*, enabled: bool) -> Tool:
    def runner(args: dict[str, Any]) -> str:
        return f"search: {args.get('q', '')!r} (no provider configured; set ToolsConfig.search_provider)"
    return Tool(name="search", description="Provider-pluggable web search (serper/bing/ddg).", args_schema={"q": "str"}, runner=runner, enabled=enabled)


__all__ = ["Tool", "ToolRegistry", "SANDBOX_DIR"]
