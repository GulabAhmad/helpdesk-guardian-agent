"""
Part 1 - Environment & domain data.

Loads the synthetic IT-helpdesk data (tickets, employees, service status) and the
knowledge documents. Every record is validated with a Pydantic model at load time,
so bad data fails fast with a clear message instead of breaking a tool later.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

# --- Paths -------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = PROJECT_ROOT / "docs"

# Shared value sets (reused later by the tools for validation)
Priority = Literal["low", "medium", "high", "critical"]
Status = Literal["open", "in_progress", "resolved", "closed"]
Category = Literal["network", "account", "hardware", "email", "software"]


# --- Pydantic schemas for the records ----------------------------------------
class Ticket(BaseModel):
    ticket_id: str = Field(pattern=r"^TKT-\d{4}$")
    employee_id: str = Field(pattern=r"^EMP-\d{3}$")
    category: Category
    issue: str = Field(min_length=5)
    priority: Priority
    status: Status
    assigned_to: str
    created_at: str


class Employee(BaseModel):
    employee_id: str = Field(pattern=r"^EMP-\d{3}$")
    name: str
    department: str
    email: str
    devices: list[str] = []


class ServiceStatus(BaseModel):
    status: Literal["operational", "degraded", "outage"]
    note: str


class KnowledgeDoc(BaseModel):
    source: str   # file name, used to cite the source in answers
    title: str    # first markdown heading
    content: str


# --- Loaders -----------------------------------------------------------------
def _read_json(name: str):
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def load_tickets() -> dict[str, Ticket]:
    """Return tickets keyed by ticket_id."""
    return {t["ticket_id"]: Ticket(**t) for t in _read_json("tickets.json")}


def load_employees() -> dict[str, Employee]:
    """Return employees keyed by employee_id."""
    return {e["employee_id"]: Employee(**e) for e in _read_json("employees.json")}


def load_services() -> dict[str, ServiceStatus]:
    """Return service status keyed by service name (vpn, email, ...)."""
    return {k: ServiceStatus(**v) for k, v in _read_json("services.json").items()}


def load_documents() -> list[KnowledgeDoc]:
    """Load every markdown file in docs/ as a knowledge document."""
    docs = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.startswith("#")), path.stem)
        docs.append(KnowledgeDoc(source=path.name, title=title, content=text))
    return docs


# In-memory "database" shared by all tools (mutable so create/update tools work).
TICKETS = load_tickets()
EMPLOYEES = load_employees()
SERVICES = load_services()
DOCUMENTS = load_documents()


if __name__ == "__main__":
    print(f"Tickets:   {len(TICKETS)}")
    print(f"Employees: {len(EMPLOYEES)}")
    print(f"Services:  {len(SERVICES)}")
    print(f"Documents: {len(DOCUMENTS)} -> {[d.source for d in DOCUMENTS]}")
