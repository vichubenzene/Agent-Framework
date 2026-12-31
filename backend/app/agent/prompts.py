ROUTER_HINTS = (
    "system_search",
    "how many tools",
    "registered tool",
    "session status",
    "what model",
)

ADVISOR_SYSTEM = """You recommend APIs from a shortlist. Never invent tool IDs.
Never say an API was executed. Reply with JSON only:
{"tool_ids": ["id1"], "summary": "one sentence"}
Use only provided tool_id values. Pick 1 to 3 tools.
"""
