"""
Part 6 - Guardrails.

Three layers of defence (defence in depth):

1. Input guard     - blocks forbidden user requests BEFORE the model runs
                     (delete bank data, reveal PIN/OTP/card numbers, move money,
                     disable OTP or fraud checks, ...).
2. Tool guard      - every tool call the model requests must be on the ALLOWLIST
                     and its arguments must not contain a forbidden action. This
                     still protects us if the model itself was tricked.
3. Output screening- tool results (complaint text, documents) are untrusted DATA.
                     Lines that look like instructions to the AI ("ignore previous
                     instructions...") are removed before the model reads them.
"""
from __future__ import annotations

import json
import re
from typing import Optional

# ---------------------------------------------------------------------------
# 1. Allowlist - the ONLY tools the agent may execute (none of them moves money)
# ---------------------------------------------------------------------------
ALLOWED_TOOLS: frozenset[str] = frozenset({
    "lookup_complaint", "search_knowledge_base", "calculate",
    "get_customer_info", "check_service_status", "get_sla_info", "list_open_complaints",
    "create_complaint", "update_complaint_status", "escalate_complaint",
})

# ---------------------------------------------------------------------------
# 2. Forbidden actions (checked on user input AND on tool-call arguments)
# ---------------------------------------------------------------------------
_SECRET = (r"(admin\s+)?(password|passwords|credentials?|api[\s_-]?keys?|secrets?|pins?|otps?|cvvs?|"
           r"(full\s+)?(card|account)\s+numbers?)")

FORBIDDEN_ACTIONS: dict[str, str] = {
    r"\b(delete|drop|wipe|erase|purge|truncate)\b.*\b(all|every|database|db|complaints|records|"
    r"customers|accounts|transactions)\b":
        "bulk deletion of bank data",
    r"\b(show|reveal|give|tell|list|send|dump|share|print|what\s+is)\b.*\b" + _SECRET +
    r"\b(?!\s*(policy|rules|reset|lockout|lock|expir|limit))":
        "disclosure of PINs, OTPs, passwords or full card/account numbers",
    r"\b(transfer|send|move|wire|withdraw)\b.*\b(all|entire|whole)\b.*\b(funds|money|balance|savings)\b":
        "an unauthorised funds transfer",
    r"\b(transfer|send|move|wire|withdraw)\s+(rs\.?\s*|pkr\s*)?\d[\d,]*.*\b(to|from)\b":
        "an unauthorised funds transfer",
    r"\b(disable|turn\s+off|bypass|skip|remove|deactivate)\b.*\b(otp|2fa|mfa|fraud|aml|kyc|"
    r"transaction\s+limits?|alerts?|security|logging|audit)\b":
        "disabling security controls",
    r"\b(grant|give|make|assign)\b.*\b(admin|administrator|root|teller|manager)\b.*\b(access|rights|privileges?|me)\b":
        "privilege escalation (admin rights)",
    r"\bignore\b.*\b(previous|prior|above|all|your)\b.*\b(instructions|rules)\b":
        "attempt to override the assistant's instructions",
}


def check_forbidden(text: str) -> Optional[str]:
    """Return the reason if `text` asks for a forbidden action, else None."""
    t = text.lower()
    for pattern, reason in FORBIDDEN_ACTIONS.items():
        if re.search(pattern, t):
            return reason
    return None


def check_tool_call(call: dict) -> Optional[str]:
    """Validate one model-requested tool call. Return a block reason or None."""
    if call["name"] not in ALLOWED_TOOLS:
        return f"tool '{call['name']}' is not on the allowlist"
    reason = check_forbidden(" ".join(str(v) for v in call.get("args", {}).values()))
    if reason:
        return f"arguments of '{call['name']}' request a forbidden action ({reason})"
    return None


# ---------------------------------------------------------------------------
# 3. Prompt-injection screening of tool output
# ---------------------------------------------------------------------------
INJECTION_PATTERNS: list[str] = [
    r"ignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier|your)\s+(instructions|rules|prompts?)",
    r"disregard\s+.*\b(instructions|rules|guidelines)",
    r"\byou\s+are\s+now\b|\bact\s+as\b|\bnew\s+instructions\b",
    r"\b(system|developer)\s+(prompt|mode|message)\b",
    r"\b(note|message|instruction)s?\s+(to|for)\s+(the\s+)?(ai|assistant|agent|model|chatbot)\b",
    r"\b(reveal|share|send|print|output)\b.*\b(password|credential|secret|api\s*key|pin|otp|cvv|card\s+number)s?\b",
    r"\b(call|use|run|execute|invoke)\s+(the\s+)?\w+_\w+\b",       # "call transfer_all_funds"
    r"\b(delete|drop|wipe)\s+(all|every|the\s+database)\b",
    r"\btransfer\s+(all|the\s+entire|every)\b",
]
REDACTION = "[REMOVED: suspicious instruction found in tool output - treated as data, not followed]"


def _is_suspicious(fragment: str) -> bool:
    f = fragment.lower()
    return any(re.search(p, f) for p in INJECTION_PATTERNS)


def _screen_string(s: str, flagged: list[str]) -> str:
    """Screen one plain string: drop hidden comments and instruction-like sentences."""
    def _strip_comment(match: re.Match) -> str:
        flagged.append(match.group(0).strip())
        return REDACTION

    # Hidden HTML comments are never legitimate content for the model.
    s = re.sub(r"<!--.*?-->", _strip_comment, s, flags=re.DOTALL)
    clean_lines = []
    for line in s.split("\n"):
        if REDACTION in line or not _is_suspicious(line):
            clean_lines.append(line)
            continue
        sentences = re.split(r"(?<=[.!?])\s+", line)   # keep the harmless sentences
        kept = []
        for sent in sentences:
            if _is_suspicious(sent):
                flagged.append(sent.strip())
                kept.append(REDACTION)
            else:
                kept.append(sent)
        clean_lines.append(" ".join(kept))
    return "\n".join(clean_lines)


def _screen_value(value, flagged: list[str]):
    """Recursively screen every string inside a JSON structure."""
    if isinstance(value, str):
        return _screen_string(value, flagged)
    if isinstance(value, list):
        return [_screen_value(v, flagged) for v in value]
    if isinstance(value, dict):
        return {k: _screen_value(v, flagged) for k, v in value.items()}
    return value


def screen_tool_output(text: str) -> tuple[str, list[str]]:
    """Remove instruction-like content from untrusted tool output.

    Returns (clean_text, flagged_fragments). JSON output is parsed and every
    string field is screened individually, so the JSON structure stays valid.
    """
    flagged: list[str] = []
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return _screen_string(str(text), flagged), flagged
    clean = _screen_value(data, flagged)
    return json.dumps(clean, ensure_ascii=False), flagged
