"""
tools.py — Wraps MCP browser tools as LangChain tools.

WHY THIS FILE EXISTS:
LangGraph's ReAct agent expects LangChain Tool objects.
The MCP server runs as a subprocess communicating over stdio.
This module launches the MCP server and proxies calls to it.
"""

import asyncio
import json
import subprocess
import sys
from langchain_core.tools import tool

# ── MCP subprocess communication ─────────────────────────────────────────────

_mcp_proc: subprocess.Popen | None = None


def _get_mcp_proc() -> subprocess.Popen:
    """Launch MCP server subprocess (once) and keep it alive."""
    global _mcp_proc
    if _mcp_proc is None or _mcp_proc.poll() is not None:
        _mcp_proc = subprocess.Popen(
            [sys.executable, "mcp_server.py"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
    return _mcp_proc


def _call_mcp_tool(tool_name: str, **kwargs) -> str:
    """
    Send a JSON-RPC call to the MCP stdio server and return the result.
    FastMCP uses JSON-RPC 2.0 over stdio.
    """
    proc = _get_mcp_proc()

    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": tool_name,
            "arguments": kwargs,
        },
    }

    try:
        proc.stdin.write(json.dumps(request) + "\n")
        proc.stdin.flush()

        # Read response (blocking)
        response_line = proc.stdout.readline()
        if not response_line:
            return f"MCP server returned empty response for {tool_name}"

        response = json.loads(response_line)

        if "error" in response:
            return f"MCP error: {response['error']}"

        result = response.get("result", {})
        # FastMCP returns content as list of text blocks
        if isinstance(result, dict) and "content" in result:
            texts = [c["text"] for c in result["content"] if c.get("type") == "text"]
            return "\n".join(texts)

        return str(result)

    except Exception as e:
        return f"MCP call failed ({tool_name}): {e}"


# ── LangChain Tools ───────────────────────────────────────────────────────────
# Each tool is a thin wrapper — the LLM decides WHEN and HOW to call them.

@tool
def open_browser(url: str) -> str:
    """Navigate to a URL. Use this to start browsing or follow a link directly."""
    return _call_mcp_tool("open_browser", url=url)


@tool
def click(description: str) -> str:
    """Click a button or link described in plain English on the current page."""
    return _call_mcp_tool("click", description=description)


@tool
def fill_form(field_description: str, value: str) -> str:
    """Fill a form field with a value. Describe the field in plain English."""
    return _call_mcp_tool("fill_form", field_description=field_description, value=value)


@tool
def extract_data(what_to_extract: str) -> str:
    """
    Extract information from the current page.
    Describe what you want in plain English, e.g.:
    'all competition names and prize amounts'
    'the main article text'
    Returns raw page text — you must parse/filter the result yourself.
    """
    return _call_mcp_tool("extract_data", what_to_extract=what_to_extract)


@tool
def screenshot() -> str:
    """Take a screenshot of the current page for debugging."""
    return _call_mcp_tool("screenshot")


@tool
def get_current_url() -> str:
    """Get the URL of the page currently loaded in the browser."""
    return _call_mcp_tool("get_current_url")


# Export all tools as a list for the agent
BROWSER_TOOLS = [
    open_browser,
    click,
    fill_form,
    extract_data,
    get_current_url,
    screenshot,
]
