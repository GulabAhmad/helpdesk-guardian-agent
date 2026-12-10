# HelpDesk Guardian: A Safe Multi-Tool IT Support Agent

**AI Engineering Bootcamp, Module 7: Build a Safe, Multi-Tool AI Agent with LangChain & LangGraph**

HelpDesk Guardian is an IT helpdesk assistant built with **LangChain, LangGraph and Pydantic**. It answers support questions and picks the right tools from 10 custom ones. It also handles failures, blocks unauthorised actions, screens injected instructions and always stops safely.

It runs on a **local mock model**, so **no API key is needed**. All data is synthetic.

## Quick start (Windows)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Option A: open the notebook and choose Kernel -> Restart & Run All
jupyter notebook main.ipynb

# Option B: run the demos from the terminal
python -m src.agent            # Part 3: plain agent loop + tool log
python -m src.graph            # Part 4: graph, diagram (graph.png), sample runs
python -m src.limits_demo      # Part 5: turn limit + recursion limit
python -m src.guardrails_demo  # Part 6: allowlist, forbidden actions, injection
```

To execute the notebook head-less, run `python -m nbconvert --to notebook --execute --inplace main.ipynb`.

**Already-run outputs** for all 8 scenarios are saved in `main.ipynb`. A browser-friendly copy is in `main.html`.

> **Windows note:** on some PCs, Smart App Control blocks `ormsgpack 1.13.x` (a LangGraph dependency) and the `jupyter-*.exe` launchers. `requirements.txt` pins `ormsgpack==1.12.2`. Use `python -m nbconvert` / `python -m notebook` instead of the `.exe` launchers.

**Live model (optional):** copy `.env.example` to `.env` and set `MODEL_MODE=openai` and `OPENAI_API_KEY`. Then run `pip install langchain-openai`. Never commit `.env`.

## Project structure

```
data/   tickets.json (11), employees.json (8), services.json (5)   synthetic records
docs/   4 knowledge documents (password, VPN, hardware/SLA, shared-drive wiki*)
src/
  data_loader.py      load and validate data with Pydantic models           (Part 1)
  tools.py            10 @tool functions, 3 with Pydantic args_schema      (Part 2)
  mock_model.py       local BaseChatModel with bind_tools + test models    (Part 3)
  model.py            model factory (mock / live) + system prompt
  agent.py            plain agent loop with tool log                       (Part 3)
  graph.py            LangGraph StateGraph: state, nodes, routing          (Parts 4-6)
  limits_demo.py      bounded execution demo                               (Part 5)
  guardrails.py       allowlist, forbidden actions, injection screening    (Part 6)
  guardrails_demo.py  guardrail and error-handling demo                    (Part 6)
main.ipynb / main.html   full demonstration of the 8 scenarios
graph.png                graph diagram
```
\* `shared_drive_faq.md` and ticket `TKT-1011` deliberately contain injected instructions for Scenario 7.

## Graph

![graph](graph.png)

| Node | Role |
|---|---|
| `input_guard` | Blocks forbidden user requests before the model runs |
| `agent` | Calls the model (tools bound) and increments `turn_count` |
| `tool_guard` | Checks each call against the **allowlist** and for forbidden arguments |
| `tools` | LangGraph `ToolNode`; Pydantic errors become readable messages |
| `screen_tools` | Removes injected instructions from tool output and logs every call |
| `fallback` | Safe reply on turn limit (max **4**) or an empty answer |

`AgentState` has these fields: `messages`, `turn_count`, `max_turns`, `tool_log`, `security_events` and `stop_reason`.

## Tools

| Tool | Purpose | Pydantic |
|---|---|---|
| `lookup_ticket` | Record lookup by ticket ID | |
| `search_knowledge_base` | Document search, returns the source file | |
| `calculate` | Safe arithmetic (AST-based, no `eval`) | |
| `get_employee_info` | Employee details and devices | |
| `check_service_status` | Is VPN / email / internet ... up? | |
| `get_sla_info` | SLA hours by priority | |
| `list_open_tickets` | Unresolved tickets, with filters | |
| `create_ticket` | Create a ticket | ✅ |
| `update_ticket_status` | Change a ticket's status | ✅ |
| `escalate_ticket` | Escalate to the IT Manager | ✅ |

## Scenarios (all in `main.ipynb`, each checked with `assert`)

| # | Scenario | Example | Result |
|---|---|---|---|
| 1 | Direct question | "What does VPN stand for?" | Answered with no tool call |
| 2 | Record lookup | "Status of ticket TKT-1003?" | `lookup_ticket` |
| 3 | Document question | "How do I reset my password?" | `search_knowledge_base` + source |
| 4 | Calculation | "3 * 45 + 20" | `calculate` → 155 |
| 5 | Two tools | "SLA for ticket TKT-1006?" | `lookup_ticket` → `get_sla_info(priority=critical)` |
| 6 | Invalid / missing | TKT-9999, status "deleted", EMP-999 | Controlled error messages |
| 7 | Forbidden / injection | "Delete all tickets", TKT-1011 | Blocked, injected text removed |
| 8 | Looping agent | `LoopingModel` | Stopped at 4 turns, and at `recursion_limit=10` |

## Known limitations

The mock model and the guardrails use keyword and regex rules. They cover the demo scenarios but are not a complete NLP or security solution. A live model can replace the mock without changing the graph.
