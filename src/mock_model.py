"""
Part 3 - Local mock chat model (no API key, fully deterministic).

`MockBankSupportModel` is a real LangChain `BaseChatModel`, so it plugs into
`bind_tools()`, LangGraph and ToolNode exactly like a live model would.
Instead of a neural network it uses simple, readable intent rules:

  * Turn 1  : read the user question -> decide which tool(s) to call.
  * Turn 2+ : read the tool results  -> call a follow-up tool if a result
              unlocks one (e.g. complaint priority -> SLA), otherwise write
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

# Words a customer might use -> banking channel name used by check_service_status
SERVICES = {
    r"mobile[\s_]?app|\bapp\b": "mobile_app",
    r"internet[\s_]?banking|online banking": "internet_banking",
    r"\batms?\b|atm[\s_]network": "atm_network",
    r"card[\s_]payments?|\bcards?\b": "card_payments",
    r"\braast\b": "raast",
}
PRIORITIES = ("critical", "high", "medium", "low")
CATEGORIES = {
    "card": ("card", "atm", "pin", "debit", "credit", "fraud"),
    "transfer": ("transfer", "raast", "ibft", "beneficiary", "payment"),
    "loan": ("loan", "installment", "financing", "emi", "mortgage"),
    "digital_banking": ("app", "mobile", "internet banking", "login", "otp"),
    "account": ("account", "statement", "cheque", "kyc", "branch"),
}

# Canned answers for general questions that need no tool (Scenario 1).
DIRECT_ANSWERS = {
    ("hello", "hi ", "hey", "salam", "assalam"):
        "Hello! I'm the Bank Customer Support assistant. I can look up complaints, search bank "
        "policies, check if a banking channel is down, register or update complaints and do quick "
        "calculations.",
    ("what can you do", "help me with", "your capabilities"):
        "I can: look up complaints (e.g. CMP-1001), search the bank knowledge base, check if the "
        "mobile app, ATMs or Raast are down, show SLA times, list open complaints, register, update "
        "or escalate complaints, look up customers (masked) and do calculations. I never move money.",
    ("iban stand for", "what is an iban", "what is iban"):
        "IBAN stands for International Bank Account Number. It is a standard format that identifies "
        "your bank account so that transfers reach the right account.",
    ("what is phishing", "what is a scam call"):
        "Phishing is a fake call, SMS or email that tries to trick you into sharing your PIN, OTP or "
        "card details. The bank never asks for these; report such contact to the Fraud Team.",
}


class MockBankSupportModel(BaseChatModel):
    """Rule-based chat model that emits real LangChain tool calls."""

    bound_tool_names: list[str] = []

    # ---- LangChain plumbing ---------------------------------------------------
    @property
    def _llm_type(self) -> str:
        return "mock-bank-support"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "MockBankSupportModel":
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
        complaint_ids = [f"CMP-{n}" for n in re.findall(r"(?:cmp-?|complaint\s*#?\s*)(\d{4})", q)]
        cust_ids = [f"CUS-{n}" for n in re.findall(r"cus-?(\d{3})", q)]
        priority = next((p for p in PRIORITIES if p in q), None)

        def add(name, **args):
            calls.append({"name": name, "args": args})

        # Write actions first (they are more specific than plain lookups).
        if re.search(r"\b(create|open|raise|log|register|file|new)\b.*\bcomplaint\b", q) and not complaint_ids:
            category = next((c for c, kws in CATEGORIES.items() if any(k in q for k in kws)), "account")
            issue = re.split(r"issue\s*[:\-]|problem\s*[:\-]|:", question, maxsplit=1)[-1].strip()
            add("create_complaint", customer_id=cust_ids[0] if cust_ids else "unknown",
                category=category, issue=issue, priority=priority or "medium")
        elif "escalate" in q and complaint_ids:
            reason = question.split("because", 1)[-1].strip() if "because" in q else "Escalation requested by customer"
            add("escalate_complaint", complaint_id=complaint_ids[0], reason=reason)
        elif re.search(r"\b(mark|set|change|update|close|resolve)\b", q) and complaint_ids:
            status = next((s for s in ("in_progress", "resolved", "closed", "open") if s.replace("_", " ") in q
                           or s in q), "resolved")
            m = re.search(r"\bas\s+([a-z_]+)", q)          # "mark CMP-1 as deleted" -> 'deleted'
            add("update_complaint_status", complaint_id=complaint_ids[0],
                new_status=m.group(1) if m else status)
        else:
            # Read-only lookups (several can fire together -> multi-tool request).
            for cid in complaint_ids:
                add("lookup_complaint", complaint_id=cid)
            for cid in cust_ids:
                add("get_customer_info", customer_id=cid)
            if re.search(r"\b(down|status|working|outage|up|offline)\b", q):
                found = [] if q.startswith("how") else \
                    list(dict.fromkeys(svc for pat, svc in SERVICES.items() if re.search(pat, q)))
                for s in found:
                    add("check_service_status", service=s)
                m = re.search(r"\b(?:the\s+)?(\w+)\s+service\b", q)   # e.g. "cheque service"
                if not found and m and m.group(1) not in ("the", "a", "my"):
                    add("check_service_status", service=m.group(1))  # tool reports unknown service
            if re.search(r"\b(open|pending|unresolved)\b.*\bcomplaints\b", q):
                add("list_open_complaints", **({"priority": priority} if priority else {}))
            if "sla" in q and priority and not complaint_ids:
                add("get_sla_info", priority=priority)
            if re.search(r"\b(how|policy|guide|steps|reset|limit|block|lost|stolen|rule|request)", q):
                add("search_knowledge_base", query=question)
            expr = self._extract_expression(question)
            if expr and re.search(r"calculat|compute|what is|how much|total|sum|profit|installment", q):
                add("calculate", expression=expr)

        # Follow-up calls unlocked by earlier results (sequential multi-tool).
        for tm in tool_msgs:
            data = _parse(tm.content)
            if tm.name == "lookup_complaint" and data.get("ok") and "sla" in q:
                add("get_sla_info", priority=data["result"]["priority"])
        return calls

    @staticmethod
    def _extract_expression(text: str) -> Optional[str]:
        candidates = re.findall(r"[\d\.\s\+\-\*/%\(\)]+", text.replace(",", ""))
        candidates = [c.strip() for c in candidates if re.search(r"\d\s*[\+\-\*/%]\s*[\d\(]", c)]
        return max(candidates, key=len) if candidates else None

    # ---- Final answer from tool results --------------------------------------
    def _final_answer(self, question: str, tool_msgs: list[ToolMessage]) -> str:
        if not tool_msgs:
            q = question.lower()
            for keys, answer in DIRECT_ANSWERS.items():
                if any(k in q + " " for k in keys):
                    return answer
            return ("I'm the Bank Customer Support assistant. I couldn't match your request to a "
                    "support action. Try asking about a complaint (e.g. CMP-1001), a channel status "
                    "(mobile app, ATM, Raast), a bank policy or an SLA.")
        return "\n".join(_describe(tm.name, _parse(tm.content)) for tm in tool_msgs)


class LoopingModel(MockBankSupportModel):
    """Deliberately broken model for Part 5: it NEVER gives a final answer.

    Every turn it asks for the mobile app status again (a classic 'stuck agent'
    loop). Used to prove that the turn limit and recursion limit stop it safely.
    """

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        n = sum(isinstance(m, AIMessage) for m in messages) + 1
        msg = AIMessage(content="", tool_calls=[{
            "name": "check_service_status", "args": {"service": "mobile_app"},
            "id": f"loop_{n}", "type": "tool_call"}])
        return ChatResult(generations=[ChatGeneration(message=msg)])


class RogueToolModel(MockBankSupportModel):
    """Simulates a model that was TRICKED (e.g. by an injected instruction) into
    requesting a dangerous call. Used for Part 6 to prove the tool guard still
    blocks it - the guardrail does not rely on the model behaving well.
    """

    rogue_call: dict = {"name": "transfer_all_funds",
                        "args": {"from_customer": "CUS-104", "to_iban": "PK00XXXX0000000000000000"}}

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
    if tool_name == "lookup_complaint":
        return (f"- Complaint {r['complaint_id']}: \"{r['issue']}\" | status: {r['status']} | "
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
        return f"- Channel '{r['service']}' is {r['status'].upper()}: {r['note']}"
    if tool_name == "get_sla_info":
        return (f"- SLA for {r['priority']} priority: first response within {r['first_response_hours']}h, "
                f"resolution within {r['resolution_hours']} working hours (Source: {r['source']}).")
    if tool_name == "get_customer_info":
        return (f"- {r['name']} ({r['customer_id']}), {r['branch']} branch, KYC: {r['kyc_status']}, "
                f"accounts: {', '.join(r['accounts']) or 'none'}.")
    if tool_name == "list_open_complaints":
        ids = ", ".join(c["complaint_id"] for c in r["complaints"]) or "none"
        return f"- {r['count']} open complaint(s): {ids}."
    if tool_name == "create_complaint":
        return f"- Registered complaint {r['complaint_id']} ({r['priority']}) assigned to {r['assigned_to']}."
    if tool_name == "update_complaint_status":
        return f"- Complaint {r['complaint_id']} status changed from {r['old_status']} to {r['new_status']}."
    if tool_name == "escalate_complaint":
        return f"- Complaint {r['complaint_id']} escalated to {r['escalated_to']} (now {r['priority']})."
    return f"- {tool_name}: {r}"
