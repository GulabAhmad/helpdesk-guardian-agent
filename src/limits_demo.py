"""
Part 5 - Bounded execution demo.

A deliberately looping agent (LoopingModel) keeps calling the same tool forever.
We show it is stopped safely by two independent mechanisms:

  Demo A - model-turn counter (max 4 turns) -> graceful fallback node
  Demo B - LangGraph recursion_limit         -> GraphRecursionError caught safely
  Demo C - normal agent is NOT affected by the limits
"""
from __future__ import annotations

import time

from src.graph import MAX_TURNS, build_graph, run_graph
from src.mock_model import LoopingModel


def timed(label: str, fn):
    print(f"\n=== {label} ===")
    start = time.perf_counter()
    state = fn()
    print(f"Finished in {time.perf_counter() - start:.2f}s -> no hang.")
    return state


def main():
    looping_app = build_graph(LoopingModel())

    # A) Our own turn counter: the 4th model turn still wants a tool -> fallback.
    a = timed(f"Demo A: looping agent vs turn limit (max_turns={MAX_TURNS})",
              lambda: run_graph(looping_app, "Is the mobile app working?"))
    assert a["stop_reason"] == "turn_limit" and a["turn_count"] == MAX_TURNS

    # B) Turn counter effectively disabled (1000) so only LangGraph's recursion
    #    limit can stop it. Each agent->tools->record_tools round = 3 steps.
    b = timed("Demo B: looping agent vs recursion_limit=10 (turn limit disabled)",
              lambda: run_graph(looping_app, "Is the mobile app working?", max_turns=1000, recursion_limit=10))
    assert b["stop_reason"] == "recursion_limit"

    # C) A normal question is unaffected by the limits.
    c = timed("Demo C: normal agent with the same limits",
              lambda: run_graph(build_graph(), "Is the mobile app down?"))
    assert c["stop_reason"] == "answered"
    print("\nAll bounded-execution checks passed.")


if __name__ == "__main__":
    main()
