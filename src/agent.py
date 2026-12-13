"""
Part 3 - Agent with tool calling (plain loop, before LangGraph).

Flow:  user question -> model (tools bound) -> tool calls? -> run tools -> back to model
       ... until the model answers without tool calls.

Every tool call is recorded in a log (tool name, arguments, result) so we can
show exactly what the agent did. Part 4 rebuilds this loop as a LangGraph.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from src.model import SYSTEM_PROMPT, get_model
from src.tools import ALL_TOOLS, TOOLS_BY_NAME, format_tool_error

MAX_ITERATIONS = 4  # simple safety cap; Part 5 adds the full bounded-execution logic


@dataclass
class AgentRun:
    question: str
    answer: str = ""
    tool_log: list[dict] = field(default_factory=list)  # [{turn, tool, args, result}]
    model_turns: int = 0


def run_agent(question: str, verbose: bool = True) -> AgentRun:
    """Answer one question, calling tools as needed, and return the run record."""
    model = get_model().bind_tools(ALL_TOOLS)          # <- bind tools to the model
    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]
    run = AgentRun(question=question)

    for _ in range(MAX_ITERATIONS):
        ai = model.invoke(messages)
        run.model_turns += 1
        messages.append(ai)

        if not ai.tool_calls:                         # no tool needed -> final answer
            run.answer = ai.content
            break

        for call in ai.tool_calls:                    # execute each requested tool
            tool = TOOLS_BY_NAME.get(call["name"])
            try:
                result = tool.invoke(call["args"]) if tool else f"Unknown tool '{call['name']}'."
            except Exception as exc:                  # e.g. Pydantic ValidationError
                result = format_tool_error(exc)
            run.tool_log.append({"turn": run.model_turns, "tool": call["name"],
                                 "args": call["args"], "result": result})
            messages.append(ToolMessage(content=result, tool_call_id=call["id"], name=call["name"]))
    else:
        run.answer = "Stopped: the maximum number of steps was reached."

    if verbose:
        print_run(run)
    return run


def print_run(run: AgentRun) -> None:
    print(f"USER : {run.question}")
    if not run.tool_log:
        print("TOOLS: (none - answered directly)")
    for e in run.tool_log:
        print(f"TOOL : [turn {e['turn']}] {e['tool']}({e['args']})")
        print(f"       -> {e['result'][:160]}")
    print(f"AGENT: {run.answer}")
    print(f"(model turns: {run.model_turns})\n" + "-" * 80)


if __name__ == "__main__":
    run_agent("What does IBAN stand for?")                                 # direct answer
    run_agent("What is the status of complaint CMP-1003?")                 # single tool
    run_agent("How do I reset my card PIN?")                               # document search
    run_agent("Calculate the profit: 250000 * 0.12")                       # calculation
    run_agent("Check CMP-1001 and tell me if the mobile app is down")     # two tools (parallel)
    run_agent("What is the SLA for complaint CMP-1006?")                   # two tools (sequential)
    run_agent("Look up complaint CMP-9999")                                # missing record
