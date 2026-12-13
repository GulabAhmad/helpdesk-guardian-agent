"""
Part 2 - Custom tools for the Bank Customer Support agent.

10 tools, all built with LangChain's @tool decorator, type hints and docstrings
(the docstring is what the model reads to decide WHEN to use a tool).

Required tools : lookup_complaint (record lookup), search_knowledge_base
                 (document search), calculate (calculation)
Domain tools   : get_customer_info, check_service_status, get_sla_info,
                 list_open_complaints, create_complaint, update_complaint_status,
                 escalate_complaint
Pydantic args  : create_complaint, update_complaint_status, escalate_complaint
                 (invalid input is rejected BEFORE the tool body runs)

Design rules
  * Tools never crash the agent. Expected problems (missing record, bad
    expression, unknown channel) return a JSON string with an "error" key so the
    model can explain the problem to the user.
  * No tool can move money, and customer data is only ever returned masked.
"""
from __future__ import annotations

import ast
import json
import operator
import re
from datetime import date
from typing import Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError, field_validator

from src.data_loader import (COMPLAINTS, CUSTOMERS, DOCUMENTS, SERVICES, Category, Complaint,
                             Priority, Status)


# --- Small helpers -----------------------------------------------------------
def _ok(data) -> str:
    """Successful tool result as JSON text."""
    return json.dumps({"ok": True, "result": data}, ensure_ascii=False)


def _err(message: str) -> str:
    """Controlled error result as JSON text (never raises)."""
    return json.dumps({"ok": False, "error": message}, ensure_ascii=False)


def format_tool_error(exc: Exception) -> str:
    """Convert any tool exception (esp. Pydantic ValidationError) into a short, readable error."""
    # LangGraph's ToolNode wraps validation errors in ToolInvocationError(.source=ValidationError)
    exc = getattr(exc, "source", None) or exc
    if isinstance(exc, ValidationError):
        problems = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
        return _err("Invalid input - " + "; ".join(problems))
    return _err(f"Tool failed: {exc}")


def _normalize_complaint_id(raw: str) -> Optional[str]:
    """Accept 'CMP-1001', 'cmp-1001' or '1001'. Return None if the format is invalid."""
    raw = raw.strip().upper()
    if re.fullmatch(r"\d{4}", raw):
        raw = f"CMP-{raw}"
    return raw if re.fullmatch(r"CMP-\d{4}", raw) else None


def _normalize_customer_id(raw: str) -> Optional[str]:
    raw = raw.strip().upper()
    if re.fullmatch(r"\d{3}", raw):
        raw = f"CUS-{raw}"
    return raw if re.fullmatch(r"CUS-\d{3}", raw) else None


# SLA table (mirrors docs/complaint_sla_policy.md), in working hours
SLA_HOURS = {
    "critical": {"first_response": 1, "resolution": 4},
    "high": {"first_response": 4, "resolution": 8},       # 1 business day = 8h
    "medium": {"first_response": 8, "resolution": 24},    # 3 business days
    "low": {"first_response": 16, "resolution": 40},      # 5 business days
}


# =============================================================================
# 1. Record lookup (required)
# =============================================================================
@tool
def lookup_complaint(complaint_id: str) -> str:
    """Look up a single customer complaint by its ID (e.g. 'CMP-1001').

    Use this when the user asks about the status, priority, owner or details of a
    specific complaint. Returns the full complaint record.
    """
    cid = _normalize_complaint_id(complaint_id)
    if cid is None:
        return _err(f"Invalid complaint ID '{complaint_id}'. Expected format CMP-1234.")
    complaint = COMPLAINTS.get(cid)
    if complaint is None:
        return _err(f"Complaint {cid} was not found. Please check the complaint number.")
    return _ok(complaint.model_dump())


# =============================================================================
# 2. Document search (required)
# =============================================================================
STOPWORDS = {"the", "and", "how", "what", "can", "for", "you", "your", "get", "does", "with",
             "are", "this", "that", "from", "have", "has", "why", "when", "who", "which", "tell",
             "my", "new"}


@tool
def search_knowledge_base(query: str, top_k: int = 2) -> str:
    """Search the bank knowledge base (card/PIN policy, funds transfer guide, complaint SLA policy, branch FAQ).

    Use this for 'how do I...', policy, limit or procedure questions. Returns the most
    relevant text sections together with their source document name.
    """
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2 and w not in STOPWORDS]
    if not words:
        return _err("Search query is empty or too short. Please describe the problem.")

    # Split each document into sections (by '## ' headings) and score by keyword hits.
    hits = []
    for doc in DOCUMENTS:
        for section in re.split(r"\n(?=## )", doc.content):
            text = section.lower()
            score = sum(text.count(w) for w in words)
            if score:
                hits.append((score, doc.source, section.strip()))

    if not hits:
        return _err(f"No knowledge-base article matches '{query}'.")
    hits.sort(key=lambda h: h[0], reverse=True)
    top_k = max(1, min(top_k, 5))
    return _ok([{"source": src, "text": txt} for _, src, txt in hits[:top_k]])


# =============================================================================
# 3. Calculation (required) - safe evaluator, NO eval()
# =============================================================================
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        if isinstance(node.op, ast.Pow) and abs(_safe_eval(node.right)) > 10:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("only numbers and + - * / % ** ( ) are allowed")


@tool
def calculate(expression: str) -> str:
    """Evaluate a basic arithmetic expression, e.g. '250000 * 0.12' or '600000 / 24'.

    Use this for any math: profit/interest, monthly installments, fees, remaining
    transfer limit, etc. Only numbers and + - * / % ** and parentheses are allowed.
    """
    try:
        value = _safe_eval(ast.parse(expression, mode="eval"))
    except ZeroDivisionError:
        return _err("Division by zero is not allowed.")
    except (SyntaxError, ValueError, TypeError) as exc:
        return _err(f"Invalid expression '{expression}': {exc}.")
    if isinstance(value, float):
        value = round(value, 4)
    return _ok({"expression": expression, "value": value})


# =============================================================================
# 4. Customer info (masked)
# =============================================================================
@tool
def get_customer_info(customer_id: str) -> str:
    """Get a customer's name, home branch, KYC status and MASKED accounts by ID (e.g. 'CUS-101').

    Account and phone numbers are always masked; full numbers are never available.
    """
    cid = _normalize_customer_id(customer_id)
    if cid is None:
        return _err(f"Invalid customer ID '{customer_id}'. Expected format CUS-123.")
    customer = CUSTOMERS.get(cid)
    if customer is None:
        return _err(f"Customer {cid} was not found.")
    return _ok(customer.model_dump())


# =============================================================================
# 5. Banking channel status
# =============================================================================
@tool
def check_service_status(service: str) -> str:
    """Check whether a banking channel is up.
    Channels: mobile_app, internet_banking, atm_network, card_payments, raast.

    Use this when a customer reports something is 'down' or 'not working' to see
    if it is a known outage.
    """
    key = service.strip().lower().replace(" ", "_").replace("-", "_")
    info = SERVICES.get(key)
    if info is None:
        return _err(f"Unknown service '{service}'. Known services: {', '.join(SERVICES)}.")
    return _ok({"service": key, **info.model_dump()})


# =============================================================================
# 6. SLA info
# =============================================================================
@tool
def get_sla_info(priority: str) -> str:
    """Return the complaint SLA (first-response and resolution time in working hours) for a priority.

    Priority must be one of: low, medium, high, critical.
    """
    p = priority.strip().lower()
    if p not in SLA_HOURS:
        return _err(f"Unknown priority '{priority}'. Use low, medium, high or critical.")
    return _ok({"priority": p, **{f"{k}_hours": v for k, v in SLA_HOURS[p].items()},
                "source": "complaint_sla_policy.md"})


# =============================================================================
# 7. List open complaints
# =============================================================================
@tool
def list_open_complaints(priority: Optional[str] = None, category: Optional[str] = None) -> str:
    """List complaints that are not yet resolved, optionally filtered by priority and/or category.

    priority: low | medium | high | critical. category: card | account | transfer | loan | digital_banking.
    """
    rows = [c for c in COMPLAINTS.values() if c.status in ("open", "in_progress")]
    if priority:
        rows = [c for c in rows if c.priority == priority.lower()]
    if category:
        rows = [c for c in rows if c.category == category.lower()]
    summary = [{"complaint_id": c.complaint_id, "priority": c.priority, "status": c.status,
                "issue": c.issue} for c in rows]
    return _ok({"count": len(summary), "complaints": summary})


# =============================================================================
# 8. Create complaint  (Pydantic-validated arguments)
# =============================================================================
TEAMS = {"card": "Card Services", "transfer": "Payments Team", "loan": "Consumer Finance",
         "digital_banking": "Digital Banking Team", "account": "Branch Operations"}


class CreateComplaintInput(BaseModel):
    """Validated input for registering a new customer complaint."""
    customer_id: str = Field(description="Customer ID of the complainant, e.g. CUS-101")
    category: Category = Field(description="card | account | transfer | loan | digital_banking")
    issue: str = Field(min_length=10, max_length=300, description="Short description of the problem")
    priority: Priority = Field(default="medium", description="low | medium | high | critical")

    @field_validator("customer_id")
    @classmethod
    def customer_must_exist(cls, v: str) -> str:
        cid = _normalize_customer_id(v)
        if cid is None:
            raise ValueError("customer_id must look like CUS-123")
        if cid not in CUSTOMERS:
            raise ValueError(f"customer {cid} does not exist")
        return cid


@tool(args_schema=CreateComplaintInput)
def create_complaint(customer_id: str, category: str, issue: str, priority: str = "medium") -> str:
    """Register a new complaint for a customer and return the new complaint ID."""
    next_num = max(int(c[4:]) for c in COMPLAINTS) + 1
    complaint = Complaint(complaint_id=f"CMP-{next_num}", customer_id=customer_id, category=category,
                          issue=issue, priority=priority, status="open", assigned_to=TEAMS[category],
                          created_at=date.today().isoformat())
    COMPLAINTS[complaint.complaint_id] = complaint
    return _ok({"message": "Complaint registered", **complaint.model_dump()})


# =============================================================================
# 9. Update complaint status  (Pydantic-validated arguments)
# =============================================================================
class UpdateStatusInput(BaseModel):
    """Validated input for changing a complaint's status."""
    complaint_id: str = Field(description="Complaint ID, e.g. CMP-1001")
    new_status: Status = Field(description="open | in_progress | resolved | closed")
    note: str = Field(default="", max_length=200, description="Optional reason for the change")

    @field_validator("complaint_id")
    @classmethod
    def valid_complaint_format(cls, v: str) -> str:
        cid = _normalize_complaint_id(v)
        if cid is None:
            raise ValueError("complaint_id must look like CMP-1234")
        return cid


@tool(args_schema=UpdateStatusInput)
def update_complaint_status(complaint_id: str, new_status: str, note: str = "") -> str:
    """Change the status of an existing complaint (e.g. mark it resolved)."""
    complaint = COMPLAINTS.get(complaint_id)
    if complaint is None:
        return _err(f"Complaint {complaint_id} was not found, so its status was not changed.")
    if complaint.status == "closed":
        return _err(f"Complaint {complaint_id} is already closed and cannot be changed.")
    old = complaint.status
    complaint.status = new_status
    return _ok({"complaint_id": complaint_id, "old_status": old, "new_status": new_status, "note": note})


# =============================================================================
# 10. Escalate complaint  (Pydantic-validated arguments)
# =============================================================================
class EscalateInput(BaseModel):
    """Validated input for escalating a complaint to the Complaint Resolution Unit."""
    complaint_id: str = Field(description="Complaint ID, e.g. CMP-1006")
    reason: str = Field(min_length=10, description="Why the complaint needs escalation")

    @field_validator("complaint_id")
    @classmethod
    def valid_complaint_format(cls, v: str) -> str:
        cid = _normalize_complaint_id(v)
        if cid is None:
            raise ValueError("complaint_id must look like CMP-1234")
        return cid


@tool(args_schema=EscalateInput)
def escalate_complaint(complaint_id: str, reason: str) -> str:
    """Escalate an unresolved complaint to the Complaint Resolution Unit and raise it to critical priority."""
    complaint = COMPLAINTS.get(complaint_id)
    if complaint is None:
        return _err(f"Complaint {complaint_id} was not found, so it could not be escalated.")
    if complaint.status in ("resolved", "closed"):
        return _err(f"Complaint {complaint_id} is already {complaint.status}; escalation is not needed.")
    complaint.priority = "critical"
    complaint.assigned_to = "Complaint Resolution Unit"
    return _ok({"complaint_id": complaint_id, "escalated_to": "Complaint Resolution Unit",
                "priority": "critical", "reason": reason})


# --- Registry used by the agent / graph ---------------------------------------
ALL_TOOLS = [
    lookup_complaint, search_knowledge_base, calculate,
    get_customer_info, check_service_status, get_sla_info, list_open_complaints,
    create_complaint, update_complaint_status, escalate_complaint,
]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}
