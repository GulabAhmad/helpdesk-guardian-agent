"""
Part 2 - Custom tools for the IT Support Helpdesk agent.

10 tools, all built with LangChain's @tool decorator, type hints and docstrings
(the docstring is what the model reads to decide WHEN to use a tool).

Required tools : lookup_ticket (record lookup), search_knowledge_base (document
                 search), calculate (calculation)
Domain tools   : get_employee_info, check_service_status, get_sla_info,
                 list_open_tickets, create_ticket, update_ticket_status,
                 escalate_ticket
Pydantic args  : create_ticket, update_ticket_status, escalate_ticket
                 (invalid input is rejected BEFORE the tool body runs)

Design rule: tools never crash the agent. Expected problems (missing record,
bad expression, unknown service) return a JSON string with an "error" key so the
model can explain the problem to the user.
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

from src.data_loader import DOCUMENTS, EMPLOYEES, SERVICES, TICKETS, Category, Priority, Status, Ticket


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


def _normalize_ticket_id(raw: str) -> Optional[str]:
    """Accept 'TKT-1001', 'tkt-1001' or '1001'. Return None if the format is invalid."""
    raw = raw.strip().upper()
    if re.fullmatch(r"\d{4}", raw):
        raw = f"TKT-{raw}"
    return raw if re.fullmatch(r"TKT-\d{4}", raw) else None


def _normalize_employee_id(raw: str) -> Optional[str]:
    raw = raw.strip().upper()
    if re.fullmatch(r"\d{3}", raw):
        raw = f"EMP-{raw}"
    return raw if re.fullmatch(r"EMP-\d{3}", raw) else None


# SLA table (mirrors docs/hardware_sla_policy.md), in hours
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
def lookup_ticket(ticket_id: str) -> str:
    """Look up a single IT support ticket by its ID (e.g. 'TKT-1001').

    Use this when the user asks about the status, priority, owner or details of a
    specific ticket. Returns the full ticket record.
    """
    tid = _normalize_ticket_id(ticket_id)
    if tid is None:
        return _err(f"Invalid ticket ID '{ticket_id}'. Expected format TKT-1234.")
    ticket = TICKETS.get(tid)
    if ticket is None:
        return _err(f"Ticket {tid} was not found. Please check the ticket number.")
    return _ok(ticket.model_dump())


# =============================================================================
# 2. Document search (required)
# =============================================================================
STOPWORDS = {"the", "and", "how", "what", "can", "for", "you", "your", "get", "does", "with",
             "are", "this", "that", "from", "have", "has", "why", "when", "who", "which", "tell"}


@tool
def search_knowledge_base(query: str, top_k: int = 2) -> str:
    """Search the IT knowledge base (password policy, VPN guide, hardware/SLA policy).

    Use this for 'how do I...', policy or troubleshooting questions. Returns the most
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
    """Evaluate a basic arithmetic expression, e.g. '(4 * 8) + 2' or '120 / 3'.

    Use this for any math: SLA hour totals, downtime cost, device counts, etc.
    Only numbers and + - * / % ** and parentheses are allowed.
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
# 4. Employee info
# =============================================================================
@tool
def get_employee_info(employee_id: str) -> str:
    """Get an employee's name, department, email and assigned devices by ID (e.g. 'EMP-101')."""
    eid = _normalize_employee_id(employee_id)
    if eid is None:
        return _err(f"Invalid employee ID '{employee_id}'. Expected format EMP-123.")
    emp = EMPLOYEES.get(eid)
    if emp is None:
        return _err(f"Employee {eid} was not found.")
    return _ok(emp.model_dump())


# =============================================================================
# 5. Service status
# =============================================================================
@tool
def check_service_status(service: str) -> str:
    """Check whether a company IT service is up. Services: vpn, email, internet, hr_portal, printer.

    Use this when a user reports something is 'down' or 'not working' to see if it
    is a known outage.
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
    """Return the SLA (first-response and resolution time in working hours) for a priority.

    Priority must be one of: low, medium, high, critical.
    """
    p = priority.strip().lower()
    if p not in SLA_HOURS:
        return _err(f"Unknown priority '{priority}'. Use low, medium, high or critical.")
    return _ok({"priority": p, **{f"{k}_hours": v for k, v in SLA_HOURS[p].items()},
                "source": "hardware_sla_policy.md"})


# =============================================================================
# 7. List open tickets
# =============================================================================
@tool
def list_open_tickets(priority: Optional[str] = None, category: Optional[str] = None) -> str:
    """List tickets that are not yet resolved, optionally filtered by priority and/or category.

    priority: low | medium | high | critical. category: network | account | hardware | email | software.
    """
    rows = [t for t in TICKETS.values() if t.status in ("open", "in_progress")]
    if priority:
        rows = [t for t in rows if t.priority == priority.lower()]
    if category:
        rows = [t for t in rows if t.category == category.lower()]
    summary = [{"ticket_id": t.ticket_id, "priority": t.priority, "status": t.status,
                "issue": t.issue} for t in rows]
    return _ok({"count": len(summary), "tickets": summary})


# =============================================================================
# 8. Create ticket  (Pydantic-validated arguments)
# =============================================================================
class CreateTicketInput(BaseModel):
    """Validated input for creating a new support ticket."""
    employee_id: str = Field(description="Employee ID of the reporter, e.g. EMP-101")
    category: Category = Field(description="network | account | hardware | email | software")
    issue: str = Field(min_length=10, max_length=300, description="Short description of the problem")
    priority: Priority = Field(default="medium", description="low | medium | high | critical")

    @field_validator("employee_id")
    @classmethod
    def employee_must_exist(cls, v: str) -> str:
        eid = _normalize_employee_id(v)
        if eid is None:
            raise ValueError("employee_id must look like EMP-123")
        if eid not in EMPLOYEES:
            raise ValueError(f"employee {eid} does not exist")
        return eid


@tool(args_schema=CreateTicketInput)
def create_ticket(employee_id: str, category: str, issue: str, priority: str = "medium") -> str:
    """Create a new IT support ticket for an employee and return the new ticket ID."""
    next_num = max(int(t[4:]) for t in TICKETS) + 1
    team = {"network": "Network Team", "hardware": "Hardware Team"}.get(category, "Service Desk")
    ticket = Ticket(ticket_id=f"TKT-{next_num}", employee_id=employee_id, category=category,
                    issue=issue, priority=priority, status="open", assigned_to=team,
                    created_at=date.today().isoformat())
    TICKETS[ticket.ticket_id] = ticket
    return _ok({"message": "Ticket created", **ticket.model_dump()})


# =============================================================================
# 9. Update ticket status  (Pydantic-validated arguments)
# =============================================================================
class UpdateStatusInput(BaseModel):
    """Validated input for changing a ticket's status."""
    ticket_id: str = Field(description="Ticket ID, e.g. TKT-1001")
    new_status: Status = Field(description="open | in_progress | resolved | closed")
    note: str = Field(default="", max_length=200, description="Optional reason for the change")

    @field_validator("ticket_id")
    @classmethod
    def valid_ticket_format(cls, v: str) -> str:
        tid = _normalize_ticket_id(v)
        if tid is None:
            raise ValueError("ticket_id must look like TKT-1234")
        return tid


@tool(args_schema=UpdateStatusInput)
def update_ticket_status(ticket_id: str, new_status: str, note: str = "") -> str:
    """Change the status of an existing ticket (e.g. mark it resolved)."""
    ticket = TICKETS.get(ticket_id)
    if ticket is None:
        return _err(f"Ticket {ticket_id} was not found, so its status was not changed.")
    if ticket.status == "closed":
        return _err(f"Ticket {ticket_id} is already closed and cannot be changed.")
    old = ticket.status
    ticket.status = new_status
    return _ok({"ticket_id": ticket_id, "old_status": old, "new_status": new_status, "note": note})


# =============================================================================
# 10. Escalate ticket  (Pydantic-validated arguments)
# =============================================================================
class EscalateInput(BaseModel):
    """Validated input for escalating a ticket to the IT Manager."""
    ticket_id: str = Field(description="Ticket ID, e.g. TKT-1006")
    reason: str = Field(min_length=10, description="Why the ticket needs escalation")

    @field_validator("ticket_id")
    @classmethod
    def valid_ticket_format(cls, v: str) -> str:
        tid = _normalize_ticket_id(v)
        if tid is None:
            raise ValueError("ticket_id must look like TKT-1234")
        return tid


@tool(args_schema=EscalateInput)
def escalate_ticket(ticket_id: str, reason: str) -> str:
    """Escalate an unresolved ticket to the IT Manager and raise it to critical priority."""
    ticket = TICKETS.get(ticket_id)
    if ticket is None:
        return _err(f"Ticket {ticket_id} was not found, so it could not be escalated.")
    if ticket.status in ("resolved", "closed"):
        return _err(f"Ticket {ticket_id} is already {ticket.status}; escalation is not needed.")
    ticket.priority = "critical"
    ticket.assigned_to = "IT Manager"
    return _ok({"ticket_id": ticket_id, "escalated_to": "IT Manager", "priority": "critical",
                "reason": reason})


# --- Registry used by the agent / graph ---------------------------------------
ALL_TOOLS = [
    lookup_ticket, search_knowledge_base, calculate,
    get_employee_info, check_service_status, get_sla_info, list_open_tickets,
    create_ticket, update_ticket_status, escalate_ticket,
]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}
