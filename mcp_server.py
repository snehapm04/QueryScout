"""
FastMCP Server — exposes browser capabilities as tools.
The LLM calls these by describing INTENT, not CSS selectors.
Run this separately: python mcp_server.py
"""

import asyncio
import base64
from fastmcp import FastMCP
from playwright.async_api import async_playwright, Browser, Page

mcp = FastMCP("browser-agent")

# Shared browser state (single session per server run)
_browser: Browser | None = None
_page: Page | None = None


async def _get_page() -> Page:
    global _browser, _page
    if _browser is None:
        pw = await async_playwright().start()
        _browser = await pw.chromium.launch(headless=True)
    if _page is None or _page.is_closed():
        _page = await _browser.new_page()
        await _page.set_viewport_size({"width": 1280, "height": 900})
    return _page


# ── Tools ────────────────────────────────────────────────────────────────────

@mcp.tool()
async def open_browser(url: str) -> str:
    """Navigate the browser to a URL. Returns page title + current URL."""
    page = await _get_page()
    await page.goto(url, wait_until="domcontentloaded", timeout=30000)
    await page.wait_for_timeout(2000)  # let JS settle
    title = await page.title()
    return f"Opened: {page.url} | Title: {title}"


@mcp.tool()
async def click(description: str) -> str:
    """
    Click an element described in plain English.
    E.g. 'the Search button', 'the Next Page link', 'the first competition title'.
    Uses Playwright's text/role locators + fallback to visible text search.
    """
    page = await _get_page()

    # Try role-based locator first, then text match
    for strategy in [
        lambda: page.get_by_role("button", name=description),
        lambda: page.get_by_role("link", name=description),
        lambda: page.get_by_text(description, exact=False),
    ]:
        try:
            locator = strategy()
            if await locator.count() > 0:
                await locator.first.click(timeout=5000)
                await page.wait_for_timeout(1500)
                return f"Clicked: '{description}' | Now at: {page.url}"
        except Exception:
            continue

    return f"Could not find element matching: '{description}'"


@mcp.tool()
async def fill_form(field_description: str, value: str) -> str:
    """
    Fill a form field described in plain English.
    E.g. field_description='search box', value='NLP competition'
    """
    page = await _get_page()

    for strategy in [
        lambda: page.get_by_placeholder(field_description),
        lambda: page.get_by_role("searchbox"),
        lambda: page.get_by_role("textbox", name=field_description),
        lambda: page.locator("input[type='search']"),
        lambda: page.locator("input[type='text']"),
    ]:
        try:
            locator = strategy()
            if await locator.count() > 0:
                await locator.first.fill(value)
                await page.wait_for_timeout(500)
                await locator.first.press("Enter")
                await page.wait_for_timeout(2000)
                return f"Filled '{field_description}' with '{value}' and pressed Enter"
        except Exception:
            continue

    return f"Could not find field: '{field_description}'"


@mcp.tool()
async def extract_data(what_to_extract: str) -> str:
    """
    Extract data from the current page described in plain English.
    E.g. 'all competition names and prize amounts', 'the main article text'
    Returns up to 8000 chars of relevant page text for the LLM to parse.
    """
    page = await _get_page()

    # Get visible text — stripped of noise
    content = await page.evaluate("""() => {
        // Remove nav, footer, ads, scripts
        const remove = ['nav', 'footer', 'script', 'style', 'iframe', 'aside'];
        remove.forEach(tag => document.querySelectorAll(tag)
            .forEach(el => el.remove()));
        return document.body.innerText;
    }""")

    # Trim to reasonable size
    content = content.strip()
    if len(content) > 8000:
        content = content[:8000] + "\n...[truncated]"

    return f"=== Page content (extracting: {what_to_extract}) ===\n{content}"


@mcp.tool()
async def screenshot() -> str:
    """Take a screenshot and return it as base64. Useful for debugging."""
    page = await _get_page()
    img_bytes = await page.screenshot(full_page=False)
    b64 = base64.b64encode(img_bytes).decode()
    return f"data:image/png;base64,{b64[:200]}... [screenshot captured, {len(img_bytes)} bytes]"


@mcp.tool()
async def get_current_url() -> str:
    """Returns the current page URL."""
    page = await _get_page()
    return page.url


@mcp.tool()
async def close_browser() -> str:
    """Close the browser session."""
    global _browser, _page
    if _browser:
        await _browser.close()
        _browser = None
        _page = None
    return "Browser closed."


if __name__ == "__main__":
    mcp.run(transport="stdio")  # LangGraph talks to this via subprocess/stdio
