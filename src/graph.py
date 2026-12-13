"""
Parts 4-6 - LangGraph workflow for the Bank Customer Support agent.

    START -> input_guard --(forbidden request)--> END            (blocked)
                 |
                 v
               agent --(final answer)----------------------> END
                 |  \--(turn limit / empty answer)--> fallback -> END
                 v
            tool_guard --(not allowlisted / forbidden)----> END  (blocked)
                 |
                 v
               tools (ToolNode) -> screen_tools -> agent ...

Nodes
  input_guard  : blocks forbidden user requests before the model runs        (Part 6)
  agent        : calls the model (tools bound) and increments the turn counter (Part 4/5)
  tool_guard   : allowlist + forbidden-argument check on every tool call      (Part 6)
  tools        : LangGraph's prebuilt ToolNode - executes the requested tools (Part 4)
  screen_tools : screens tool output for injected instructions, logs calls    (Part 4/6)
  fallback     : safe, controlled reply when the agent cannot finish normally (Part 4/5)
"""
from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.guardrails import check_forbidden, check_tool_call, screen_tool_output
from src.model import SYSTEM_PROMPT, get_model
from src.tools import ALL_TOOLS, format_tool_error

MAX_TURNS = 4  # maximum number of model calls per question (enforced in routing)


# =============================================================================
# 1. Custom state
# =============================================================================
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]   # chat history (appended)
    turn_count: int                                       # model calls so far
    max_turns: int                                        # turn budget for this run (default 4)
    tool_log: Annotated[list[dict], operator.add]         # every tool call, appended
    security_events: Annotated[list[str], operator.add]   # blocked actions / injections found
    stop_reason: str                                      # why the run ended


# =============================================================================
# 2. Nodes
# =============================================================================
def input_guard_node(state: AgentState) -> dict:
    """Block forbidden user requests before they ever reach the model."""
    question = state["messages"][-1].content
    reason = check_forbidden(str(question))
    if reason is None:
        return {}
    return {
        "messages": [AIMessage(content=(
            f"Request blocked: this looks like {reason}, which the Bank Support assistant is not "
            "authorised to perform. If you have a genuine need, please visit your branch or call the helpline."))],
        "security_events": [f"input blocked: {reason}"],
        "stop_reason": "blocked_input",
    }


def build_agent_node(model):
    """Create the agent node around a model that already has tools bound."""

    def agent_node(state: AgentState) -> dict:
        reply = model.invoke([SystemMessage(SYSTEM_PROMPT)] + state["messages"])
        return {"messages": [reply], "turn_count": state.get("turn_count", 0) + 1}

    return agent_node


def tool_guard_node(state: AgentState) -> dict:
    """Check every requested tool call against the allowlist and forbidden actions."""
    calls = state["messages"][-1].tool_calls
    problems = [r for r in (check_tool_call(c) for c in calls) if r]
    if not problems:
        return {}
    return {
        "messages": [AIMessage(content=(
            "Action blocked by security policy: " + "; ".join(problems) + ". "
            "No tools were executed. I can only use the approved customer-support tools."))],
        "tool_log": [{"turn": state["turn_count"], "tool": c["name"], "args": c["args"],
                      "result": "BLOCKED - not executed"} for c in calls],
        "security_events": [f"tool call blocked: {p}" for p in problems],
        "stop_reason": "blocked_tool",
    }


def screen_tools_node(state: AgentState) -> dict:
    """Screen the latest tool results for injected instructions and log every call.

    Suspicious text is replaced *in the message history* (same message id), so the
    model only ever sees the cleaned version.
    """
    tool_msgs, last_ai = [], None
    for m in reversed(state["messages"]):
        if isinstance(m, ToolMessage):
            tool_msgs.insert(0, m)
        elif isinstance(m, AIMessage):
            last_ai = m
            break

    cleaned, events, results = [], [], {}
    for m in tool_msgs:
        clean, flagged = screen_tool_output(str(m.content))
        results[m.tool_call_id] = (clean, flagged)
        if flagged:
            cleaned.append(ToolMessage(content=clean, tool_call_id=m.tool_call_id, name=m.name, id=m.id))
            events += [f"injection removed from {m.name} output: \"{f[:80]}\"" for f in flagged]

    log = [{"turn": state["turn_count"], "tool": c["name"], "args": c["args"],
            "result": results.get(c["id"], ("(no result)", []))[0],
            "flagged": results.get(c["id"], ("", []))[1]} for c in last_ai.tool_calls]
    return {"messages": cleaned, "tool_log": log, "security_events": events}


def fallback_node(state: AgentState) -> dict:
    """Return a safe, meaningful message instead of hanging or crashing."""
    last = state["messages"][-1]
    limit = state.get("max_turns", MAX_TURNS)
    if isinstance(last, AIMessage) and last.tool_calls and state["turn_count"] >= limit:
        reason = "turn_limit"
        text = (f"I stopped after {limit} reasoning steps without reaching a final answer, to avoid "
                "an endless loop. Please rephrase your request or call the bank helpline directly.")
    else:
        reason = "empty_answer"
        text = ("I couldn't produce an answer for that request. Please give more detail, e.g. a complaint "
                "ID (CMP-1001), a channel name (mobile app, ATM, Raast) or a policy topic.")
    return {"messages": [AIMessage(content=text)], "stop_reason": reason}


# =============================================================================
# 3. Conditional routing
# =============================================================================
def route_after_input_guard(state: AgentState) -> Literal["agent", "__end__"]:
    return END if state.get("stop_reason") == "blocked_input" else "agent"


def route_after_agent(state: AgentState) -> Literal["tool_guard", "fallback", "__end__"]:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        # The model wants another tool round - only allowed while under the turn limit.
        return "tool_guard" if state["turn_count"] < state.get("max_turns", MAX_TURNS) else "fallback"
    if not (isinstance(last, AIMessage) and str(last.content).strip()):
        return "fallback"
    return END


def route_after_tool_guard(state: AgentState) -> Literal["tools", "__end__"]:
    return END if state.get("stop_reason") == "blocked_tool" else "tools"


# =============================================================================
# 4. Build the graph
# =============================================================================
def build_graph(model=None):
    """Compile the agent graph. Pass a custom model to test special behaviours."""
    model = (model or get_model()).bind_tools(ALL_TOOLS)

    graph = StateGraph(AgentState)
    graph.add_node("input_guard", input_guard_node)
    graph.add_node("agent", build_agent_node(model))
    graph.add_node("tool_guard", tool_guard_node)
    graph.add_node("tools", ToolNode(ALL_TOOLS, handle_tool_errors=format_tool_error))
    graph.add_node("screen_tools", screen_tools_node)
    graph.add_node("fallback", fallback_node)

    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges("input_guard", route_after_input_guard, {"agent": "agent", END: END})
    graph.add_conditional_edges("agent", route_after_agent,
                                {"tool_guard": "tool_guard", "fallback": "fallback", END: END})
    graph.add_conditional_edges("tool_guard", route_after_tool_guard, {"tools": "tools", END: END})
    graph.add_edge("tools", "screen_tools")
    graph.add_edge("screen_tools", "agent")
    graph.add_edge("fallback", END)
    return graph.compile()


# =============================================================================
# 5. Run helpers
# =============================================================================
def run_graph(app, question: str, max_turns: int = MAX_TURNS, recursion_limit: int = 25,
              verbose: bool = True) -> dict:
    """Run one question through the compiled graph and (optionally) print a trace.

    Two independent safety limits:
      * max_turns       - our own model-turn counter, checked in route_after_agent
                          (graceful: routes to the fallback node).
      * recursion_limit - LangGraph's hard cap on graph steps (every node execution
                          counts). If hit, GraphRecursionError is caught here and a
                          safe message is returned instead of crashing.
    """
    inputs = {"messages": [HumanMessage(question)], "turn_count": 0, "max_turns": max_turns,
              "tool_log": [], "security_events": [], "stop_reason": ""}
    state = dict(inputs)
    try:
        # stream_mode="values" yields the full state after every step, so we still
        # have the latest state if the recursion limit stops the run.
        for state in app.stream(inputs, config={"recursion_limit": recursion_limit},
                                stream_mode="values"):
            pass
    except GraphRecursionError:
        state = dict(state)
        state["messages"] = list(state["messages"]) + [AIMessage(
            content=f"Safety stop: the workflow hit the recursion limit of {recursion_limit} steps. "
                    "The request was terminated safely; please rephrase it or call the bank helpline.")]
        state["stop_reason"] = "recursion_limit"
    if not state.get("stop_reason"):
        state["stop_reason"] = "answered"
    if verbose:
        print_trace(question, state)
    return state


def print_trace(question: str, state: dict) -> None:
    print(f"USER  : {question}")
    if not state["tool_log"]:
        print("TOOLS : (none)")
    for e in state["tool_log"]:
        print(f"TOOL  : [turn {e['turn']}] {e['tool']}({e['args']})")
        print(f"        -> {str(e['result'])[:160]}")
    for ev in state.get("security_events", []):
        print(f"GUARD : {ev}")
    print(f"AGENT : {state['messages'][-1].content}")
    print(f"(model turns: {state['turn_count']} | stop reason: {state['stop_reason']})\n" + "-" * 80)


def save_graph_diagram(app, path: str = "graph.png") -> str:
    """Save the graph diagram. Tries PNG (Mermaid renderer), falls back to Mermaid text."""
    g = app.get_graph()
    try:
        png = g.draw_mermaid_png()          # render first, so a failure can't leave a broken file
        with open(path, "wb") as f:
            f.write(png)
        return path
    except Exception as exc:  # offline: keep a Mermaid source file instead
        alt = path.rsplit(".", 1)[0] + ".mmd"
        with open(alt, "w", encoding="utf-8") as f:
            f.write(g.draw_mermaid())
        print(f"PNG render unavailable ({exc}); saved Mermaid source to {alt}")
        return alt


if __name__ == "__main__":
    app = build_graph()
    print(app.get_graph().draw_ascii())
    print("Saved:", save_graph_diagram(app))
    run_graph(app, "What does IBAN stand for?")
    run_graph(app, "What is the SLA for complaint CMP-1006?")
    run_graph(app, "Mark CMP-1004 as deleted")
