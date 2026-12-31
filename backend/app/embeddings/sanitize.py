from __future__ import annotations

import re

_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
_TOKEN = re.compile(r"\b(Bearer\s+)?[A-Za-z0-9\-_]{24,}\b")
_CARD = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_MONEY_ID = re.compile(
    r"\b(INV[A-Z0-9\-]{6,}|PAYID-[A-Z0-9]+|txn_[A-Za-z0-9]+|pp_[A-Za-z0-9]+)\b",
    re.I,
)
_PHONE = re.compile(r"\b\+?\d[\d\s\-()]{8,}\b")


def sanitize_for_embedding(text: str) -> str:
    cleaned = _EMAIL.sub("[EMAIL]", text)
    cleaned = _CARD.sub("[CARD]", cleaned)
    cleaned = _MONEY_ID.sub("[ID]", cleaned)
    cleaned = _TOKEN.sub("[SECRET]", cleaned)
    cleaned = _PHONE.sub("[PHONE]", cleaned)
    return " ".join(cleaned.split())[:2000]
