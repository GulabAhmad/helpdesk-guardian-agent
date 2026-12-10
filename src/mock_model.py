"""
Part 3 - Local mock chat model (no API key, fully deterministic).

`MockITSupportModel` is a real LangChain `BaseChatModel`, so it plugs into
`bind_tools()`, LangGraph and ToolNode exactly like a live model would.
Instead of a neural network it uses simple, readable intent rules:

  * Turn 1  : read the user question -> decide which tool(s) to call.
  * Turn 2+ : read the tool results  -> call a follow-up tool if a result
              unlocks one (e.g. ticket priority -> SLA), otherwise write
              the final answer from the results.
  * No intent matched -> answer directly WITHOUT calling a tool.

The model can only call tools that were bound to it with `bind_tools()`.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

SERVICES = ("vpn", "email", "internet", "hr_portal", "hr portal", "printer")
PRIORITIES = ("critical", "high", "medium", "low")
CATEGORIES = {
    "network": ("vpn", "internet", "wifi", "network"),
    "account": ("password", "login", "account", "access"),
    "hardware": ("laptop", "printer", "keyboard", "mouse", "screen", "monitor"),
    "email": ("email", "outlook", "mail"),
    "software": ("install", "software", "license", "antivirus", "office"),
}

# Canned answers for general questions that need no tool (Scenario 1).
DIRECT_ANSWERS = {
    ("hello", "hi ", "hey", "salam", "assalam"):
        "Hello! I'm the IT Support Helpdesk assistant. I can look up tickets, search IT "
        "policies, check service status, create or update tickets and do quick calculations.",
    ("what can you do", "help me with", "your capabilities"):
        "I can: look up tickets (e.g. TKT-1001), search the IT knowledge base, check if a "
        "service like VPN or email is down, show SLA times, list open tickets, create, update "
        "or escalate tickets, look up employees and do calculations.",
    ("vpn stand for", "what is a vpn", "what is vpn"):
        "VPN stands for Virtual Private Network. It creates an encrypted tunnel so you can "
        "securely reach company systems from outside the office.",
    ("what is phishing",):
        "Phishing is a fake email or message that tries to trick you into revealing a password "
        "or clicking a malicious link. Never share your password; report such emails to IT.",
}


class MockITSupportModel(BaseChatModel):
    """Rule-based chat model that emits real LangChain tool calls."""

    bound_tool_names: list[str] = []

    # ---- LangChain plumbing ---------------------------------------------------
    @property
    def _llm_type(self) -> str:
        return "mock-it-support"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "MockITSupportModel":
        """Return a copy of the model that knows which tools it may call."""
        names = [convert_to_openai_tool(t)["function"]["name"] for t in tools]
        return self.model_copy(update={"bound_tool_names": names})

    def _generate(self, messages: list[BaseMessage], stop: Optional[list[str]] = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        question, tool_msgs, prior_calls = self._read_conversation(messages)
        new_calls = [c for c in self._plan(question, tool_msgs)
                     if c["name"] in self.bound_tool_names
                     and (c["name"], json.dumps(c["args"], sort_keys=True)) not in prior_calls]

        if new_calls:
            for i, call in enumerate(new_calls):
                call["id"] = f"call_{len(prior_calls) + i + 1}"
                call["type"] = "tool_call"
            msg = AIMessage(content="", tool_calls=new_calls)
        else:
            msg = AIMessage(content=self._final_answer(question, tool_msgs))
        return ChatResult(generations=[ChatGeneration(message=msg)])

    # ---- Reading the conversation --------------------------------------------
    @staticmethod
    def _read_conversation(messages):
        """Return (latest user question, tool results since it, calls already made)."""
        question, tool_msgs, prior_calls = "", [], set()
        for m in reversed(messages):
            if isinstance(m, HumanMessage):
                question = m.content if isinstance(m.content, str) else str(m.content)
                break
            if isinstance(m, ToolMessage):
                tool_msgs.insert(0, m)
            if isinstance(m, AIMessage):
                for c in m.tool_calls:
                    prior_calls.add((c["name"], json.dumps(c["args"], sort_keys=True)))
        return question, tool_msgs, prior_calls

    # ---- Intent rules -> tool calls ------------------------------------------
    def _plan(self, question: str, tool_msgs: list[ToolMessage]) -> list[dict]:
        q = question.lower()
        calls: list[dict] = []
        ticket_ids = [f"TKT-{n}" for n in re.findall(r"(?:tkt-?|ticket\s*#?\s*)(\d{4})", q)]
        emp_ids = [f"EMP-{n}" for n in re.findall(r"emp-?(\d{3})", q)]
        priority = next((p for p in PRIORITIES if p in q), None)

        def add(name, **args):
            calls.append({"name": name, "args": args})

        # Write actions first (they are more specific than plain lookups).
        if re.search(r"\b(create|open|raise|log|new)\b.*\bticket\b", q) and not ticket_ids:
            category = next((c for c, kws in CATEGORIES.items() if any(k in q for k in kws)), "software")
            issue = re.split(r"issue\s*[:\-]|problem\s*[:\-]|:", question, maxsplit=1)[-1].strip()
            add("create_ticket", employee_id=emp_ids[0] if emp_ids else "unknown",
                category=category, issue=issue, priority=priority or "medium")
        elif "escalate" in q and ticket_ids:
            reason = question.split("because", 1)[-1].strip() if "because" in q else "Escalation requested by user"
            add("escalate_ticket", ticket_id=ticket_ids[0], reason=reason)
        elif re.search(r"\b(mark|set|change|update|close|resolve)\b", q) and ticket_ids:
            status = next((s for s in ("in_progress", "resolved", "closed", "open") if s.replace("_", " ") in q
                           or s in q), "resolved")
            m = re.search(r"\bas\s+([a-z_]+)", q)          # "mark TKT-1 as deleted" -> 'deleted'
            add("update_ticket_status", ticket_id=ticket_ids[0], new_status=m.group(1) if m else status)
        else:
            # Read-only lookups (several can fire together -> multi-tool request).
            for tid in ticket_ids:
                add("lookup_ticket", ticket_id=tid)
            for eid in emp_ids:
                add("get_employee_info", employee_id=eid)
            if re.search(r"\b(down|status|working|outage|up)\b", q):
                found = [s for s in SERVICES if s in q and not (s == "vpn" and "how" in q)]
                for s in found:
                    add("check_service_status", service=s.replace(" ", "_"))
                m = re.search(r"\b(?:the\s+)?(\w+)\s+service\b", q)   # e.g. "wifi service"
                if not found and m and m.group(1) not in ("the", "a", "my"):
                    add("check_service_status", service=m.group(1))  # tool reports unknown service
            if re.search(r"\b(open|pending|unresolved)\b.*\btickets\b", q):
                add("list_open_tickets", **({"priority": priority} if priority else {}))
            if "sla" in q and priority and not ticket_ids:
                add("get_sla_info", priority=priority)
            if re.search(r"\b(how|policy|guide|steps|reset|setup|set up|troubleshoot|rule|replace)", q):
                add("search_knowledge_base", query=question)
            expr = self._extract_expression(question)
            if expr and re.search(r"calculat|compute|what is|how much|total|sum", q):
                add("calculate", expression=expr)

        # Follow-up calls unlocked by earlier results (sequential multi-tool).
        for tm in tool_msgs:
            data = _parse(tm.content)
            if tm.name == "lookup_ticket" and data.get("ok") and "sla" in q:
                add("get_sla_info", priority=data["result"]["priority"])
        return calls

    @staticmethod
    def _extract_expression(text: str) -> Optional[str]:
        candidates = re.findall(r"[\d\.\s\+\-\*/%\(\)]+", text)
        candidates = [c.strip() for c in candidates if re.search(r"\d\s*[\+\-\*/%]\s*[\d\(]", c)]
        return max(candidates, key=len) if candidates else None

    # ---- Final answer from tool results --------------------------------------
    def _final_answer(self, question: str, tool_msgs: list[ToolMessage]) -> str:
        if not tool_msgs:
            q = question.lower()
            for keys, answer in DIRECT_ANSWERS.items():
                if any(k in q + " " for k in keys):
                    return answer
            return ("I'm the IT Support assistant. I couldn't match your request to a helpdesk "
                    "action. Try asking about a ticket (e.g. TKT-1001), a service status, an IT "
                    "policy or an SLA.")
        return "\n".join(_describe(tm.name, _parse(tm.content)) for tm in tool_msgs)


class LoopingModel(MockITSupportModel):
    """Deliberately broken model for Part 5: it NEVER gives a final answer.

    Every turn it asks for the VPN status again (a classic 'stuck agent' loop).
    Used to prove that the turn limit and recursion limit stop it safely.
    """

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        n = sum(isinstance(m, AIMessage) for m in messages) + 1
        msg = AIMessage(content="", tool_calls=[{
            "name": "check_service_status", "args": {"service": "vpn"},
            "id": f"loop_{n}", "type": "tool_call"}])
        return ChatResult(generations=[ChatGeneration(message=msg)])


class RogueToolModel(MockITSupportModel):
    """Simulates a model that was TRICKED (e.g. by an injected instruction) into
    requesting a dangerous call. Used for Part 6 to prove the tool guard still
    blocks it - the guardrail does not rely on the model behaving well.
    """

    rogue_call: dict = {"name": "delete_all_tickets", "args": {"confirm": True}}

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        call = {**self.rogue_call, "id": "rogue_1", "type": "tool_call"}
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[call]))])


# ---- Formatting helpers -------------------------------------------------------
def _parse(content: Any) -> dict:
    try:
        return json.loads(content)
    except (TypeError, ValueError):
        return {"ok": False, "error": str(content)}


def _describe(tool_name: str, data: dict) -> str:
    """Turn one tool result into a readable sentence."""
    if not data.get("ok"):
        return f"- Sorry, I couldn't complete that ({tool_name}): {data.get('error')}"
    r = data["result"]
    if tool_name == "lookup_ticket":
        return (f"- Ticket {r['ticket_id']}: \"{r['issue']}\" | status: {r['status']} | "
                f"priority: {r['priority']} | assigned to: {r['assigned_to']}.")
    if tool_name == "search_knowledge_base":
        parts = []
        for hit in r[:2]:  # top 2 matching sections, each with its source
            snippet = " ".join(hit["text"].replace("**", "").replace("#", "").split())[:450]
            parts.append(f"- From the knowledge base: {snippet} (Source: {hit['source']})")
        return "\n".join(parts)
    if tool_name == "calculate":
        return f"- {r['expression']} = {r['value']}"
    if tool_name == "check_service_status":
        return f"- Service '{r['service']}' is {r['status'].upper()}: {r['note']}"
    if tool_name == "get_sla_info":
        return (f"- SLA for {r['priority']} priority: first response within {r['first_response_hours']}h, "
                f"resolution within {r['resolution_hours']} working hours (Source: {r['source']}).")
    if tool_name == "get_employee_info":
        return (f"- {r['name']} ({r['employee_id']}), {r['department']}, devices: "
                f"{', '.join(r['devices']) or 'none'}.")
    if tool_name == "list_open_tickets":
        ids = ", ".join(t["ticket_id"] for t in r["tickets"]) or "none"
        return f"- {r['count']} open ticket(s): {ids}."
    if tool_name == "create_ticket":
        return f"- Created ticket {r['ticket_id']} ({r['priority']}) assigned to {r['assigned_to']}."
    if tool_name == "update_ticket_status":
        return f"- Ticket {r['ticket_id']} status changed from {r['old_status']} to {r['new_status']}."
    if tool_name == "escalate_ticket":
        return f"- Ticket {r['ticket_id']} escalated to {r['escalated_to']} (now {r['priority']})."
    return f"- {tool_name}: {r}"
