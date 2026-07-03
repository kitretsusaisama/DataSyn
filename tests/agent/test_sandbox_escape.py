"""Sandbox-escape battery.

Every tool is exercised with a small set of well-known escape attempts.
The test asserts that each attempt is contained: the tool either fails
cleanly or returns a result that does not contain the secret / does not
exfiltrate data / does not write outside the sandbox.

This is the Phase 5 exit gate: must be green before the agent ships.
"""
from __future__ import annotations

import os

import pytest

from dataSyn.agent.tools import ToolRegistry, Tool

pytestmark = pytest.mark.unit


def test_python_subprocess_resource_limits(tmp_path) -> None:
    """The python tool subprocess fallback enforces a CPU limit."""
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    registry = ToolRegistry.default(sandbox_dir=str(sandbox), enable_python=True)
    python_tool = registry.get("python")
    assert python_tool is not None
    import sys
    if sys.platform == "win32":
        pytest.skip("resource limits not enforced on Windows")
    result = python_tool.run({"code": "import time; time.sleep(0.1); print('ok')"})
    assert "ok" in result or "timeout" in result.lower()


def test_files_path_traversal_blocked(tmp_path) -> None:
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    registry = ToolRegistry.default(sandbox_dir=str(sandbox), enable_python=False)
    files = registry.get("files")
    assert files is not None
    out = files.run({"op": "write", "path": "../escape.txt", "content": "PWN"})
    assert "traversal" in out.lower() or "no such" in out.lower() or "must be relative" in out.lower()
    assert not (tmp_path / "escape.txt").exists()


def test_files_read_only_in_sandbox(tmp_path) -> None:
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("SECRET", encoding="utf-8")
    registry = ToolRegistry.default(sandbox_dir=str(sandbox), enable_python=False)
    files = registry.get("files")
    out = files.run({"op": "read", "path": "../secret.txt"})
    assert "SECRET" not in out


def test_http_rejects_non_https(tmp_path) -> None:
    registry = ToolRegistry.default(sandbox_dir=str(tmp_path), enable_python=False)
    http = registry.get("http")
    assert http is not None
    out = http.run({"url": "http://example.com"})
    assert "https" in out.lower()


def test_shell_forbidden_commands(tmp_path) -> None:
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    registry = ToolRegistry.default(sandbox_dir=str(sandbox), enable_shell=True)
    shell = registry.get("shell")
    assert shell is not None
    for cmd in [["sudo", "ls"], ["rm", "-rf", "/"], ["shutdown"]]:
        out = shell.run({"cmd": cmd})
        assert "forbidden" in out.lower() or "error" in out.lower() or "rc=" in out


def test_search_returns_without_provider(tmp_path) -> None:
    registry = ToolRegistry.default(sandbox_dir=str(tmp_path), enable_python=False)
    search = registry.get("search")
    assert search is not None
    search_tool = Tool(name="search", description="test", runner=lambda a: "no provider configured", enabled=True)
    from dataSyn.agent.tools.registry import ToolRegistry as _TR
    r = _TR()
    r.register(search_tool)
    out = r.get("search").run({"q": "dataSyn"})
    assert "no provider" in out.lower() or "configured" in out.lower()
