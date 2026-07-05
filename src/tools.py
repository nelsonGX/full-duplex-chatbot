"""Tool definitions + dispatch for cognition. Local, keyless, side-effect-free.

Tools only ever run on the finalize path (real user turn), never during
speculation — see cognition.Speculator. Keeping them side-effect-free is a
second safety net: an accidental speculative call can't do harm.
"""
from __future__ import annotations

import asyncio
import json
import urllib.parse
import urllib.request
from datetime import datetime

from .logging_setup import get_logger

log = get_logger("tools")

TOOLS = [
    {
        "name": "get_current_time",
        "description": "Get the current local date and time. Use when someone asks "
                       "what time or day it is, or you need to reason about 'now'.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "web_search",
        "description": "Look up a fact on the web (people, places, definitions, current "
                       "events). Returns a short summary. Use for things outside your "
                       "knowledge or that may have changed.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to look up"}},
            "required": ["query"],
        },
    },
]


def _get_current_time() -> str:
    return datetime.now().astimezone().strftime("%A %Y-%m-%d %H:%M %Z")


def _web_search(query: str) -> str:
    # ponytail: DuckDuckGo Instant Answer — keyless, stdlib. Swap for a real
    # search API if instant answers prove too thin.
    url = "https://api.duckduckgo.com/?" + urllib.parse.urlencode(
        {"q": query, "format": "json", "no_html": 1, "skip_disambig": 1})
    with urllib.request.urlopen(url, timeout=5) as r:
        data = json.load(r)
    if data.get("AbstractText"):
        return data["AbstractText"]
    if data.get("Answer"):
        return str(data["Answer"])
    for topic in data.get("RelatedTopics", []):
        if isinstance(topic, dict) and topic.get("Text"):
            return topic["Text"]
    return f"No good result for '{query}'."


async def dispatch(name: str, tool_input: dict) -> str:
    """Run a tool by name, return a string result. Never raises."""
    try:
        if name == "get_current_time":
            return await asyncio.to_thread(_get_current_time)
        if name == "web_search":
            return await asyncio.to_thread(_web_search, tool_input.get("query", ""))
        return f"Unknown tool: {name}"
    except Exception as e:  # keep the conversation alive on any tool failure
        log.warning("tool_error", tool=name, err=str(e))
        return f"Tool {name} failed: {e}"


if __name__ == "__main__":
    import asyncio as _a
    assert ":" in _a.run(dispatch("get_current_time", {}))
    assert _a.run(dispatch("nope", {})).startswith("Unknown tool")
    print("ok:", _a.run(dispatch("get_current_time", {})))
