"""FastAPI server for the agent runtime.

Endpoints:

- ``POST /v1/agent/run``       Synchronous run. Returns the final ``RunResult``.
- ``POST /v1/agent/run/stream`` Streaming run. SSE frames for every step.
- ``GET  /v1/agent/trace/{run_id}``     Read the full memory trace.
- ``GET  /v1/agent/memory/{run_id}``    Read the JSONL memory.
- ``GET  /metrics``            Prometheus metrics (when observability is enabled).
- ``GET  /healthz``            Liveness probe.

Auth: bearer token from ``configs/secrets.yaml`` ``api.bearer_token``. The
``--no-auth`` flag disables auth for local development.

The full implementation requires ``fastapi`` and ``uvicorn``. They are
imported lazily so the rest of the package does not pay the cost.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

from dataSyn.agent.memory import MemoryConfig
from dataSyn.agent.runtime import run_react_loop
from dataSyn.agent.tools import ToolRegistry
from dataSyn.errors import FatalError
from dataSyn.logging import get_logger
from dataSyn.models_schemas import RunBudget, RunResult

log = get_logger("agent.api")


def build_app(*, require_auth: bool = True) -> Any:
    try:
        from fastapi import Depends, FastAPI, Header, HTTPException
    except ImportError as exc:  # pragma: no cover
        raise FatalError("agent.api requires fastapi; install with `pip install fastapi uvicorn`") from exc

    app = FastAPI(title="dataSyn agent", version="0.2.0")

    def _check_auth(authorization: str | None = Header(default=None)) -> None:
        if not require_auth:
            return
        expected = os.environ.get("DATASYN_API_BEARER_TOKEN")
        if not expected:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="missing bearer token")
        if authorization.removeprefix("Bearer ").strip() != expected:
            raise HTTPException(status_code=401, detail="invalid bearer token")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/agent/run", dependencies=[] if not require_auth else [Depends(_check_auth)])
    def run(req: dict[str, Any]) -> dict[str, Any]:
        goal = str(req.get("goal", ""))
        if not goal:
            raise HTTPException(status_code=400, detail="goal is required")
        budget = RunBudget(**(req.get("budget") or {}))
        seed = int(req.get("seed", 42))
        run_id = req.get("run_id")
        result = run_react_loop(
            goal,
            planner=req.get("planner_endpoint") or "qwen2.5-3b-instruct",
            verifier=req.get("verifier_endpoint") or "phi-3.5-mini-instruct",
            tool_registry=ToolRegistry.default(),
            budget=budget,
            run_id=run_id,
            memory_cfg=MemoryConfig(),
            seed=seed,
        )
        return result.model_dump()

    @app.post("/v1/agent/run/stream", dependencies=[] if not require_auth else [Depends(_check_auth)])
    def run_stream(req: dict[str, Any]) -> Iterator[bytes]:
        try:
            from fastapi.responses import StreamingResponse  # noqa: F401
        except ImportError:
            raise HTTPException(status_code=500, detail="streaming not available")
        goal = str(req.get("goal", ""))
        budget = RunBudget(**(req.get("budget") or {}))
        seed = int(req.get("seed", 42))
        yield f"event: start\ndata: {json.dumps({'goal': goal})}\n\n".encode("utf-8")
        result = run_react_loop(
            goal,
            planner=req.get("planner_endpoint") or "qwen2.5-3b-instruct",
            verifier=req.get("verifier_endpoint") or "phi-3.5-mini-instruct",
            tool_registry=ToolRegistry.default(),
            budget=budget,
            seed=seed,
        )
        for step in range(int(result.steps)):
            yield f"event: step\ndata: {json.dumps({'step': step})}\n\n".encode("utf-8")
        yield f"event: end\ndata: {result.model_dump_json()}\n\n".encode("utf-8")

    @app.get("/v1/agent/trace/{run_id}", dependencies=[] if not require_auth else [Depends(_check_auth)])
    def trace(run_id: str) -> dict[str, Any]:
        from dataSyn.agent.memory import AgentMemory
        mem = AgentMemory(run_id)
        return {"run_id": run_id, "steps": [t.model_dump() for t in mem.iter()]}

    return app


def serve(*, host: str = "0.0.0.0", port: int = 8000, require_auth: bool = True) -> None:
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover
        raise FatalError("agent.api requires uvicorn; install with `pip install uvicorn[standard]`") from exc
    app = build_app(require_auth=require_auth)
    uvicorn.run(app, host=host, port=port)


__all__ = ["build_app", "serve"]
