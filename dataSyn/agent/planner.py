"""ReAct planner.

``plan(goal, tools, history, *, planner, budget) -> (thought, action)`` is
the planner's ReAct step. The planner can be:

- a local ``LoadedModel`` (HuggingFace causal LM) from the warm pool, or
- a remote OpenAI-compatible endpoint (``planner_endpoint`` config).

The verifier (``agent.verifier``) runs in parallel and stamps each step
with a verdict. The runtime stores the step in memory and persists it to
``agent/{run_id}/memory.jsonl`` so a run can be resumed.
"""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from dataSyn.errors import FatalError
from dataSyn.logging import get_logger
from dataSyn.models_schemas import RunBudget

log = get_logger("agent.planner")

REACT_PROMPT = (
    "You are a careful ReAct agent. Given the goal and the history of "
    "previous thoughts, actions, and observations, decide the next step.\n"
    "Respond with a JSON object of the form "
    '{"thought": string, "action": {"name": string, "args": object}} or '
    '{"thought": string, "final_answer": string} if the goal is met.\n'
    "Be specific; no prose outside the JSON."
)


def _parse_react(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError("planner did not return a JSON object")
    snippet = m.group(0).replace("\n", " ")
    return json.loads(snippet)


def _format_history(history: Sequence[dict[str, Any]]) -> str:
    if not history:
        return "(no history yet)"
    out: list[str] = []
    for i, h in enumerate(history[-10:]):
        out.append(
            f"Step {i}: thought={h.get('thought', '')[:200]!r} "
            f"action={h.get('action')} observation={str(h.get('observation', ''))[:200]!r}"
        )
    return "\n".join(out)


def _format_tools(tools: Sequence[dict[str, Any]]) -> str:
    if not tools:
        return "(no tools available)"
    return "\n".join(
        f"- {t.get('name')}: {t.get('description', '').strip()}"
        + (f" args={t.get('args')}" if t.get("args") else "")
        for t in tools
    )


def _call_planner(
    planner: Any,
    prompt: str,
    *,
    max_new_tokens: int,
    temperature: float,
    seed: int,
) -> dict[str, Any]:
    if isinstance(planner, str):
        return _call_remote(planner, prompt, max_new_tokens=max_new_tokens, temperature=temperature, seed=seed)
    from dataSyn.models.inference import generate
    res = generate(
        planner,
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=0.95,
        seed=seed,
    )
    return _parse_react(res["text"])


def _call_remote(
    endpoint: str,
    prompt: str,
    *,
    max_new_tokens: int,
    temperature: float,
    seed: int,
) -> dict[str, Any]:
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover
        raise FatalError("remote planner requires httpx; install with `pip install httpx`") from exc
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    resp = httpx.post(
        url,
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "seed": int(seed),
        },
        timeout=60.0,
    )
    resp.raise_for_status()
    body = resp.json()
    text = body["choices"][0]["message"]["content"]
    return _parse_react(text)


def plan(
    goal: str,
    tools: Sequence[dict[str, Any]],
    history: Sequence[dict[str, Any]],
    *,
    planner: Any,
    budget: RunBudget,
    step: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """One ReAct step. Returns a parsed action dict or ``{"final_answer": ...}``."""
    if step >= budget.max_steps:
        return {"thought": "step budget exhausted", "final_answer": "(step budget exhausted)"}
    prompt = (
        f"{REACT_PROMPT}\n\n"
        f"Goal: {goal}\n\n"
        f"Tools:\n{_format_tools(tools)}\n\n"
        f"History:\n{_format_history(history)}\n\n"
        f"JSON:"
    )
    return _call_planner(
        planner,
        prompt,
        max_new_tokens=512,
        temperature=0.2,
        seed=seed + step,
    )


__all__ = ["plan"]
