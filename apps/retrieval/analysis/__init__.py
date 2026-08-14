"""Grounded analysis agent (opt-in `analysis` route).

A planner (1 LLM call) decomposes a request into a plan of DETERMINISTIC tool calls; an executor
runs them; a synthesizer (1 LLM call) narrates. The model only plans and narrates — every number
and every chart comes from the typed tools in `tools.py`, so bespoke analyses stay as grounded as
the canned market kinds. See doc/agents.md.
"""
