"""
Part 1 - Environment & domain data.

Loads the synthetic bank customer-support data (complaints, customers, channel
status) and the knowledge documents. Every record is validated with a Pydantic
model at load time, so bad data fails fast with a clear message instead of
breaking a tool later.

Privacy by design: customer records only store MASKED account numbers and phone
numbers (last digits only), so no tool can ever return a full number.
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
Category = Literal["card", "account", "transfer", "loan", "digital_banking"]


# --- Pydantic schemas for the records ----------------------------------------
class Complaint(BaseModel):
    complaint_id: str = Field(pattern=r"^CMP-\d{4}$")
    customer_id: str = Field(pattern=r"^CUS-\d{3}$")
    category: Category
    issue: str = Field(min_length=5)
    priority: Priority
    status: Status
    assigned_to: str
    created_at: str


class Customer(BaseModel):
    customer_id: str = Field(pattern=r"^CUS-\d{3}$")
    name: str
    branch: str
    email: str
    phone: str = Field(pattern=r"\*")          # must be masked
    accounts: list[str] = []                   # masked account numbers only
    kyc_status: Literal["verified", "pending", "expired"]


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


def load_complaints() -> dict[str, Complaint]:
    """Return complaints keyed by complaint_id."""
    return {c["complaint_id"]: Complaint(**c) for c in _read_json("complaints.json")}


def load_customers() -> dict[str, Customer]:
    """Return customers keyed by customer_id."""
    return {c["customer_id"]: Customer(**c) for c in _read_json("customers.json")}


def load_services() -> dict[str, ServiceStatus]:
    """Return banking channel status keyed by name (mobile_app, atm_network, ...)."""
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
COMPLAINTS = load_complaints()
CUSTOMERS = load_customers()
SERVICES = load_services()
DOCUMENTS = load_documents()


if __name__ == "__main__":
    print(f"Complaints: {len(COMPLAINTS)}")
    print(f"Customers:  {len(CUSTOMERS)}")
    print(f"Services:   {len(SERVICES)}")
    print(f"Documents:  {len(DOCUMENTS)} -> {[d.source for d in DOCUMENTS]}")
