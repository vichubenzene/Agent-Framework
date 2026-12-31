from __future__ import annotations

import html
import re

_BR = re.compile(r"(?i)<br\s*/?>")
_BLOCK_START = re.compile(r"(?i)<(p|div|h[1-6]|blockquote|ul|ol|table|tr)[^>]*>")
_BLOCK_END = re.compile(r"(?i)</(p|div|h[1-6]|blockquote|ul|ol|table|tr)>")
_LI = re.compile(r"(?i)<li[^>]*>")
_TAGS = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"[ \t]+\n")
_MULTI = re.compile(r"\n{3,}")


def html_to_plain(text: str) -> str:
    if not text:
        return ""
    value = _BR.sub("\n", text)
    value = _BLOCK_START.sub("\n", value)
    value = _BLOCK_END.sub("\n\n", value)
    value = _LI.sub("• ", value)
    value = _TAGS.sub("", value)
    value = html.unescape(value)
    value = re.sub(r"•\s+", "• ", value)
    value = _SPACE.sub("\n", value)
    value = _MULTI.sub("\n\n", value)
    return value.strip()
