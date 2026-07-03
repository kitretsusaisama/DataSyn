"""Agent runtime: the ReAct loop.

``run_react_loop(goal, *, planner, verifier, tool_registry, budget) ->
RunResult`` drives the planner through ``RunBudget.max_steps`` steps,
dispatching tool calls to the registered tools and persisting every step
to memory. The runtime exits when the planner emits a ``final_answer`` or
when any budget is hit.

The planner and verifier can be local ``LoadedModel`` instances or remote
OpenAI-compatible endpoints. Tool calls are dispatched through the
sandboxed ``ToolRegistry``.
"""
from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from typing import Any

from dataSyn.agent.memory import AgentMemory, MemoryConfig
from dataSyn.agent.planner import plan
from dataSyn.agent.tools.registry import ToolRegistry
from dataSyn.agent.verifier import verify
from dataSyn.errors import FatalError
from dataSyn.logging import get_logger
from dataSyn.models_schemas import RunBudget, RunResult
from dataSyn.utils.cost import get_global as get_cost
from dataSyn.utils.time import now_iso

log = get_logger("agent.runtime")


def _planner_tools(tools: Sequence[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for t in tools:
        out.append({
            "name": t.name,
            "description": t.description,
            "args": t.args_schema,
        })
    return out


def run_react_loop(
    goal: str,
    *,
    planner: Any,
    verifier: Any | None = None,
    tool_registry: ToolRegistry | None = None,
    budget: RunBudget | None = None,
    run_id: str | None = None,
    memory_cfg: MemoryConfig | None = None,
    seed: int = 42,
) -> RunResult:
    """Run the ReAct loop. Returns a strict ``RunResult``."""
    if not goal:
        raise FatalError("run_react_loop requires a non-empty goal")
    budget = budget or RunBudget()
    run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
    memory = AgentMemory(run_id, cfg=memory_cfg or MemoryConfig())
    registry = tool_registry or ToolRegistry.default()
    history: list[dict[str, Any]] = []
    final_answer = ""
    finished_reason: str = "ok"
    started = time.monotonic()
    cost_ledger = get_cost()

    for step in range(int(budget.max_steps)):
        if time.monotonic() - started > budget.max_wallclock_s:
            finished_reason = "timeout"
            break
        if cost_ledger.snapshot().cost_usd_total > budget.max_cost_usd:
            finished_reason = "budget"
            break
        if memory.tokens_used() > budget.max_tokens:
            finished_reason = "budget"
            break

        action = plan(
            goal,
            _planner_tools(list(registry)),
            history,
            planner=planner,
            budget=budget,
            step=step,
            seed=seed,
        )
        thought = str(action.get("thought", ""))[:2000]
        memory.append(step, "planner", thought, tool_call=action.get("action"))
        history.append({"thought": thought, "action": action.get("action"), "observation": ""})

        if "final_answer" in action:
            final_answer = str(action["final_answer"])
            memory.append(step, "system", f"final_answer: {final_answer[:2000]}")
            break

        tool_call = action.get("action") or {}
        tool_name = str(tool_call.get("name", ""))
        tool_args = tool_call.get("args") or {}
        tool = registry.get(tool_name)
        if tool is None:
            observation = f"unknown tool: {tool_name}"
        else:
            try:
                observation = tool.run(tool_args)
            except Exception as exc:
                observation = f"tool error: {exc!r}"
        observation = str(observation)[:4000]
        memory.append(step, "tool", observation, tool_call={"name": tool_name, "args": tool_args}, tool_result={"observation": observation})
        history[-1]["observation"] = observation

        if verifier is not None and tool_name:
            try:
                v = verify(observation, observation, verifier=verifier, seed=seed + step)
            except Exception as exc:
                v = None
                log.warning("agent.verifier.error", extra={"err": str(exc)})
            if v is not None:
                memory.append(step, "verifier", v.reason or "", verifier_verdict=v)
    else:
        # The for-loop exhausted budget.max_steps without a final_answer.
        finished_reason = "budget"

    wallclock = time.monotonic() - started
    return RunResult(
        run_id=run_id,
        goal=goal,
        final_answer=final_answer or "(no final_answer emitted)",
        steps=len(history),
        tokens_used=int(memory.tokens_used()),
        cost_usd=float(cost_ledger.snapshot().cost_usd_total),
        wallclock_s=float(wallclock),
        finished_reason=finished_reason,  # type: ignore[arg-type]
    )


__all__ = ["run_react_loop"]
