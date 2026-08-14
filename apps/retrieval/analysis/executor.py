"""Executor — validate a plan, then run its deterministic steps.

`validate` is pure/strict: it rejects anything outside the toolbelt/op-set, a forward or dangling
`$ref`, or an over-long plan — so a mis-plan is refused *before* any tool runs, never half-executed.
`run` executes steps in order, resolving `$ref`s; a step that errors is recorded and its dependents
are skipped (fail-soft), so one bad step degrades the answer rather than crashing it.
"""
from __future__ import annotations

from time import perf_counter
from typing import Any

from .tools import COMPUTE_OPS, TOOLS


def _refs(arg: Any) -> set[str]:
    """All step ids referenced (recursively) by an args value."""
    if isinstance(arg, dict):
        if set(arg) == {"$ref"} and isinstance(arg["$ref"], str):
            return {arg["$ref"]}
        return set().union(*(_refs(v) for v in arg.values())) if arg else set()
    if isinstance(arg, list):
        return set().union(*(_refs(v) for v in arg)) if arg else set()
    return set()


def validate(plan: dict, max_steps: int) -> tuple[bool, str]:
    """Return (ok, message). ok=False with a plain message for a decline or an invalid plan."""
    if plan.get("decline"):
        return False, plan["decline"]
    steps = plan.get("steps") or []
    if not steps:
        return False, "The planner produced no steps."
    if len(steps) > max_steps:
        return False, f"Plan too long ({len(steps)} steps > {max_steps})."

    seen: set[str] = set()
    for step in steps:
        sid, tool, args = step.get("id"), step.get("tool"), step.get("args") or {}
        if not sid or sid in seen:
            return False, f"Duplicate or missing step id: {sid!r}."
        if tool not in TOOLS:
            return False, f"Unknown tool: {tool!r}."
        if tool == "compute" and args.get("op") not in COMPUTE_OPS:
            return False, f"Unknown compute op: {args.get('op')!r}."
        missing = _refs(args) - seen  # every ref must point to an EARLIER step (⇒ acyclic)
        if missing:
            return False, f"Step {sid} references unknown/forward step(s): {sorted(missing)}."
        seen.add(sid)
    return True, ""


def _resolve(arg: Any, handles: dict) -> Any:
    if isinstance(arg, dict):
        if set(arg) == {"$ref"}:
            return handles[arg["$ref"]].value
        return {k: _resolve(v, handles) for k, v in arg.items()}
    if isinstance(arg, list):
        return [_resolve(v, handles) for v in arg]
    return arg


def _ms(t: float) -> int:
    return int((perf_counter() - t) * 1000)


def run(plan: dict) -> dict:
    """Execute a validated plan. Returns {handles, records, artifacts, ok}. Never raises."""
    handles: dict = {}
    failed: set[str] = set()
    records: list[dict] = []
    for step in plan["steps"]:
        sid, tool, args = step["id"], step["tool"], step.get("args") or {}
        deps = _refs(args)
        if any(r in failed or r not in handles for r in deps):
            failed.add(sid)
            records.append({"id": sid, "tool": tool, "ok": False,
                            "summary": "skipped (a dependency failed)", "ms": 0})
            continue
        t = perf_counter()
        try:
            handle = TOOLS[tool](**_resolve(args, handles))
            handles[sid] = handle
            records.append({"id": sid, "tool": tool, "ok": True, "kind": handle.kind,
                            "label": handle.label, "summary": handle.summary, "ms": _ms(t)})
        except Exception as exc:  # noqa: BLE001 — one bad step degrades, never crashes the answer
            failed.add(sid)
            records.append({"id": sid, "tool": tool, "ok": False,
                            "summary": f"error: {type(exc).__name__}: {exc}", "ms": _ms(t)})
    artifacts = [h for h in handles.values() if h.kind == "chart" and h.svg]
    return {"handles": handles, "records": records, "artifacts": artifacts,
            "ok": any(r["ok"] for r in records)}
