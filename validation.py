"""
validator.py — Independent validation layer for agent output.

WHAT IT DOES:
  For each competition the agent reported, this validator:
  1. Parses the agent's claimed fields (name, prize, url, deadline)
  2. Web-searches the competition name independently (DuckDuckGo, no API key)
  3. Scrapes the found URL to extract the real prize/deadline
  4. Compares agent's claim vs scraped truth
  5. Returns a ValidationReport with per-field PASS/FAIL/WARN + confidence score

WHY THIS IS NEEDED:
  Agents hallucinate in predictable ways:
  - Misread "$5,000" as "$50,000" (off-by-10x)
  - Construct plausible but wrong URLs (/competitions/nlp-2024 vs /c/nlp-comp-2024)
  - Paraphrase competition names slightly wrong
  - Confuse deadline year (2024 vs 2025)

  This layer re-derives facts from raw web sources independently,
  so the final output has a trust score per claim.
"""

import re
import json
import asyncio
import urllib.parse
from dataclasses import dataclass, field, asdict
from typing import Optional

import httpx
from bs4 import BeautifulSoup
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class CompetitionClaim:
    """One competition as reported by the agent."""
    name: str
    prize: Optional[str] = None       # e.g. "$10,000" or "10000"
    url: Optional[str] = None
    deadline: Optional[str] = None
    description: Optional[str] = None


@dataclass
class FieldResult:
    status: str          # "PASS" | "FAIL" | "WARN" | "UNVERIFIABLE"
    agent_value: str
    scraped_value: str
    note: str


@dataclass
class ValidationResult:
    competition_name: str
    verified_url: Optional[str]
    url_reachable: bool
    fields: dict[str, FieldResult]
    confidence_score: float          # 0.0 – 1.0
    verdict: str                     # "VERIFIED" | "PARTIAL" | "LIKELY_HALLUCINATION"


@dataclass
class ValidationReport:
    total: int
    verified: int
    partial: int
    hallucinated: int
    results: list[ValidationResult]
    summary: str


# ── Web search (DuckDuckGo, no API key needed) ────────────────────────────────

async def web_search(query: str, max_results: int = 5) -> list[dict]:
    """
    Search DuckDuckGo HTML and return list of {title, url, snippet}.
    No API key. Uses the lite HTML endpoint.
    """
    encoded = urllib.parse.quote_plus(query)
    search_url = f"https://html.duckduckgo.com/html/?q={encoded}"

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    async with httpx.AsyncClient(follow_redirects=True, timeout=15) as client:
        try:
            resp = await client.get(search_url, headers=headers)
            resp.raise_for_status()
        except Exception as e:
            print(f"  ⚠ Search failed for '{query}': {e}")
            return []

    soup = BeautifulSoup(resp.text, "html.parser")
    results = []

    for result_div in soup.select(".result")[:max_results]:
        title_tag = result_div.select_one(".result__title a")
        snippet_tag = result_div.select_one(".result__snippet")
        if not title_tag:
            continue

        href = title_tag.get("href", "")
        # DuckDuckGo wraps URLs — extract the real one
        if "uddg=" in href:
            href = urllib.parse.unquote(href.split("uddg=")[-1].split("&")[0])

        results.append({
            "title": title_tag.get_text(strip=True),
            "url": href,
            "snippet": snippet_tag.get_text(strip=True) if snippet_tag else "",
        })

    return results


# ── Web scraper ───────────────────────────────────────────────────────────────

async def scrape_page(url: str) -> str:
    """
    Fetch a URL and return cleaned visible text (up to 6000 chars).
    Used to independently extract prize/deadline from competition pages.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
        )
    }

    async with httpx.AsyncClient(follow_redirects=True, timeout=20) as client:
        try:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
        except Exception as e:
            return f"SCRAPE_ERROR: {e}"

    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove noise
    for tag in soup(["script", "style", "nav", "footer", "iframe", "aside"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)

    # Collapse blank lines
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    text = "\n".join(lines)

    return text[:6000] if len(text) > 6000 else text


# ── LLM-based field extractor ─────────────────────────────────────────────────

async def extract_fields_from_scraped(
    scraped_text: str,
    competition_name: str,
    llm: ChatGoogleGenerativeAI,
) -> dict:
    """
    Ask Gemini to pull structured fields from raw scraped page text.
    Returns dict with keys: prize, deadline, name_on_page, url_confirmed
    Responds ONLY in JSON.
    """
    prompt = f"""Extract structured data from this competition page text.

Competition we're looking for: "{competition_name}"

Page text:
{scraped_text[:3000]}

Respond ONLY with a JSON object (no markdown, no explanation):
{{
  "name_on_page": "exact competition name as shown on the page, or null",
  "prize": "prize amount as shown (e.g. '$10,000' or 'No prize' or null if not found)",
  "deadline": "submission deadline as shown, or null",
  "is_this_the_right_page": true or false
}}"""

    try:
        resp = llm.invoke([HumanMessage(content=prompt)])
        text = resp.content.strip()
        # Strip markdown fences if present
        text = re.sub(r"^```json\s*|```$", "", text, flags=re.MULTILINE).strip()
        return json.loads(text)
    except Exception as e:
        return {
            "name_on_page": None,
            "prize": None,
            "deadline": None,
            "is_this_the_right_page": False,
            "parse_error": str(e),
        }


# ── Prize comparison ──────────────────────────────────────────────────────────

def normalize_prize(prize_str: Optional[str]) -> Optional[float]:
    """
    Convert prize strings to float for comparison.
    "$10,000" → 10000.0  |  "10k" → 10000.0  |  "No prize" → 0.0
    """
    if not prize_str:
        return None
    s = prize_str.lower().replace(",", "").replace("$", "").strip()
    if any(x in s for x in ["no prize", "none", "n/a", "swag"]):
        return 0.0
    # Handle "10k" or "10K"
    if s.endswith("k"):
        try:
            return float(s[:-1]) * 1000
        except ValueError:
            pass
    # Extract first number found
    nums = re.findall(r"\d+\.?\d*", s)
    if nums:
        val = float(nums[0])
        # If it looks like cents (e.g. 10000 → $10,000 is fine; but 10 → probably $10)
        return val
    return None


def compare_prizes(agent_prize: Optional[str], scraped_prize: Optional[str]) -> FieldResult:
    """Compare two prize strings with tolerance for formatting differences."""
    if not agent_prize and not scraped_prize:
        return FieldResult("UNVERIFIABLE", str(agent_prize), str(scraped_prize), "Neither source has prize data")

    if not scraped_prize:
        return FieldResult("UNVERIFIABLE", str(agent_prize), "not found", "Could not scrape prize")

    a_val = normalize_prize(agent_prize)
    s_val = normalize_prize(scraped_prize)

    if a_val is None or s_val is None:
        return FieldResult(
            "WARN", str(agent_prize), str(scraped_prize),
            "Could not parse one or both prize amounts for comparison"
        )

    if a_val == 0 and s_val == 0:
        return FieldResult("PASS", agent_prize, scraped_prize, "Both indicate no prize")

    if s_val == 0:
        return FieldResult("FAIL", agent_prize, scraped_prize, "Agent claims prize but page shows none")

    # Allow 5% tolerance for rounding
    if abs(a_val - s_val) / max(s_val, 1) < 0.05:
        return FieldResult("PASS", agent_prize, scraped_prize, f"Match: ${a_val:,.0f} ≈ ${s_val:,.0f}")

    ratio = a_val / s_val if s_val else 0
    note = f"Mismatch: agent=${a_val:,.0f}, scraped=${s_val:,.0f} (ratio={ratio:.2f}x)"
    return FieldResult("FAIL", agent_prize, scraped_prize, note)


def compare_deadlines(agent_deadline: Optional[str], scraped_deadline: Optional[str]) -> FieldResult:
    """Loose comparison — checks if key date tokens overlap."""
    if not agent_deadline and not scraped_deadline:
        return FieldResult("UNVERIFIABLE", str(agent_deadline), str(scraped_deadline), "No deadline data in either")
    if not scraped_deadline:
        return FieldResult("UNVERIFIABLE", str(agent_deadline), "not found", "Could not scrape deadline")

    # Extract 4-digit years and month names for fuzzy comparison
    def tokens(s):
        s = s.lower()
        years = set(re.findall(r"\b20\d{2}\b", s))
        months = set(re.findall(
            r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\b", s
        ))
        return years | months

    a_tokens = tokens(str(agent_deadline))
    s_tokens = tokens(str(scraped_deadline))

    if not a_tokens or not s_tokens:
        return FieldResult("WARN", str(agent_deadline), str(scraped_deadline), "Could not parse dates for comparison")

    overlap = a_tokens & s_tokens
    if overlap:
        return FieldResult("PASS", agent_deadline, scraped_deadline, f"Shared tokens: {overlap}")
    else:
        return FieldResult(
            "WARN", agent_deadline, scraped_deadline,
            f"Dates differ — agent: {a_tokens}, scraped: {s_tokens}"
        )


def compare_names(agent_name: str, page_name: Optional[str]) -> FieldResult:
    """Fuzzy name match — ignores case/punctuation."""
    if not page_name:
        return FieldResult("UNVERIFIABLE", agent_name, "not found", "Name not extracted from page")

    def normalize(s):
        return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()

    a = normalize(agent_name)
    p = normalize(page_name)

    if a == p:
        return FieldResult("PASS", agent_name, page_name, "Exact match")

    # Token overlap
    a_words = set(a.split())
    p_words = set(p.split())
    overlap = len(a_words & p_words) / max(len(a_words | p_words), 1)

    if overlap >= 0.6:
        return FieldResult("PASS", agent_name, page_name, f"Strong token overlap ({overlap:.0%})")
    elif overlap >= 0.3:
        return FieldResult("WARN", agent_name, page_name, f"Partial name match ({overlap:.0%})")
    else:
        return FieldResult("FAIL", agent_name, page_name, f"Names differ significantly ({overlap:.0%} overlap)")


# ── Score + verdict ───────────────────────────────────────────────────────────

def compute_confidence(url_reachable: bool, fields: dict[str, FieldResult]) -> tuple[float, str]:
    """
    Confidence score based on field outcomes.
    Returns (score 0-1, verdict string).
    """
    if not url_reachable:
        return 0.1, "LIKELY_HALLUCINATION"

    weights = {"name": 0.3, "prize": 0.4, "deadline": 0.2, "url": 0.1}
    score_map = {"PASS": 1.0, "WARN": 0.5, "UNVERIFIABLE": 0.6, "FAIL": 0.0}

    total_weight = 0
    total_score = 0

    for field_name, result in fields.items():
        w = weights.get(field_name, 0.1)
        s = score_map.get(result.status, 0.5)
        total_weight += w
        total_score += w * s

    confidence = total_score / total_weight if total_weight > 0 else 0.5

    if confidence >= 0.75:
        verdict = "VERIFIED"
    elif confidence >= 0.45:
        verdict = "PARTIAL"
    else:
        verdict = "LIKELY_HALLUCINATION"

    return round(confidence, 2), verdict


# ── Core validator ────────────────────────────────────────────────────────────

async def validate_competition(
    claim: CompetitionClaim,
    llm: ChatGoogleGenerativeAI,
) -> ValidationResult:
    """
    Full validation pipeline for one competition claim:
    search → scrape → extract → compare → score
    """
    print(f"\n  🔍 Validating: {claim.name}")

    # Step 1: Find the real URL via web search
    search_query = f"{claim.name} Kaggle competition prize"
    search_results = await web_search(search_query, max_results=5)

    verified_url = None
    url_reachable = False

    # Prefer Kaggle URLs from search results
    for r in search_results:
        if "kaggle.com" in r["url"].lower():
            verified_url = r["url"]
            break

    # Fallback: use agent's URL if search found nothing
    if not verified_url and claim.url:
        verified_url = claim.url

    # If agent gave a URL, check if it matches search findings
    url_field_result = FieldResult(
        status="UNVERIFIABLE",
        agent_value=str(claim.url),
        scraped_value=str(verified_url),
        note="No URL to compare"
    )

    if verified_url:
        if claim.url:
            if claim.url.rstrip("/") == verified_url.rstrip("/"):
                url_field_result = FieldResult("PASS", claim.url, verified_url, "URLs match exactly")
            elif urllib.parse.urlparse(claim.url).path == urllib.parse.urlparse(verified_url).path:
                url_field_result = FieldResult("PASS", claim.url, verified_url, "URL paths match")
            else:
                url_field_result = FieldResult(
                    "WARN", claim.url, verified_url,
                    "Agent URL differs from search-found URL"
                )
        else:
            url_field_result = FieldResult("UNVERIFIABLE", "none provided", verified_url, "Agent gave no URL")

    # Step 2: Scrape the competition page
    scraped_text = ""
    if verified_url:
        print(f"     Scraping: {verified_url}")
        scraped_text = await scrape_page(verified_url)
        url_reachable = not scraped_text.startswith("SCRAPE_ERROR")
        if not url_reachable:
            print(f"     ⚠ Scrape failed: {scraped_text}")

    # Step 3: Extract structured fields from scraped page
    scraped_fields = {}
    if url_reachable and scraped_text:
        scraped_fields = await extract_fields_from_scraped(scraped_text, claim.name, llm)
        print(f"     Scraped fields: {scraped_fields}")

    # Step 4: Compare each field
    name_result = compare_names(claim.name, scraped_fields.get("name_on_page"))
    prize_result = compare_prizes(claim.prize, scraped_fields.get("prize"))
    deadline_result = compare_deadlines(claim.deadline, scraped_fields.get("deadline"))

    fields = {
        "name": name_result,
        "prize": prize_result,
        "deadline": deadline_result,
        "url": url_field_result,
    }

    # Step 5: Score
    confidence, verdict = compute_confidence(url_reachable, fields)

    status_icons = {"PASS": "✅", "FAIL": "❌", "WARN": "⚠️", "UNVERIFIABLE": "❓"}
    for fname, fres in fields.items():
        print(f"     {status_icons.get(fres.status, '?')} {fname}: {fres.status} — {fres.note}")
    print(f"     → Confidence: {confidence:.0%} | Verdict: {verdict}")

    return ValidationResult(
        competition_name=claim.name,
        verified_url=verified_url,
        url_reachable=url_reachable,
        fields=fields,
        confidence_score=confidence,
        verdict=verdict,
    )


# ── Agent output parser ───────────────────────────────────────────────────────

def parse_agent_output(agent_summary: str, llm: ChatGoogleGenerativeAI) -> list[CompetitionClaim]:
    """
    Parse the agent's free-text summary into structured CompetitionClaim objects.
    Uses Gemini to extract the structured data — handles any format the agent used.
    """
    prompt = f"""Extract competition data from this summary text.

{agent_summary}

Respond ONLY with a JSON array (no markdown, no explanation):
[
  {{
    "name": "Competition Name",
    "prize": "$10,000",
    "url": "https://...",
    "deadline": "March 2025",
    "description": "brief description"
  }},
  ...
]

Include ALL competitions mentioned. Use null for missing fields."""

    try:
        resp = llm.invoke([HumanMessage(content=prompt)])
        text = resp.content.strip()
        text = re.sub(r"^```json\s*|```$", "", text, flags=re.MULTILINE).strip()
        data = json.loads(text)
        return [CompetitionClaim(**item) for item in data]
    except Exception as e:
        print(f"⚠ Could not parse agent output: {e}")
        return []


# ── Main validation entry point ───────────────────────────────────────────────

async def validate_agent_output(agent_summary: str) -> ValidationReport:
    """
    Full validation pipeline.
    Input:  agent's free-text summary string
    Output: ValidationReport with per-competition verdicts
    """
    print("\n" + "=" * 60)
    print("🛡️  VALIDATION LAYER")
    print("=" * 60)

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    # Parse agent output into structured claims
    print("\n📝 Parsing agent output...")
    claims = parse_agent_output(agent_summary, llm)

    if not claims:
        return ValidationReport(
            total=0, verified=0, partial=0, hallucinated=0,
            results=[],
            summary="Could not parse any competition claims from agent output."
        )

    print(f"   Found {len(claims)} competition claims to validate")

    # Validate each claim (with concurrency limit to avoid hammering servers)
    semaphore = asyncio.Semaphore(3)

    async def validate_with_semaphore(claim):
        async with semaphore:
            return await validate_competition(claim, llm)

    results = await asyncio.gather(
        *[validate_with_semaphore(c) for c in claims],
        return_exceptions=False,
    )

    # Tally verdicts
    verified = sum(1 for r in results if r.verdict == "VERIFIED")
    partial = sum(1 for r in results if r.verdict == "PARTIAL")
    hallucinated = sum(1 for r in results if r.verdict == "LIKELY_HALLUCINATION")

    # Build human-readable summary
    lines = [
        f"Validated {len(results)} competitions:",
        f"  ✅ VERIFIED:              {verified}",
        f"  ⚠️  PARTIAL:              {partial}",
        f"  ❌ LIKELY HALLUCINATION:  {hallucinated}",
        "",
    ]

    for r in results:
        icon = {"VERIFIED": "✅", "PARTIAL": "⚠️", "LIKELY_HALLUCINATION": "❌"}.get(r.verdict, "?")
        lines.append(f"{icon} {r.competition_name}")
        lines.append(f"   Confidence: {r.confidence_score:.0%} | URL: {r.verified_url or 'not found'}")
        for fname, fres in r.fields.items():
            if fres.status in ("FAIL", "WARN"):
                lines.append(f"   ⚠ {fname}: {fres.note}")
        lines.append("")

    return ValidationReport(
        total=len(results),
        verified=verified,
        partial=partial,
        hallucinated=hallucinated,
        results=results,
        summary="\n".join(lines),
    )


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Test with a mock agent output to verify the validator works independently
    mock_agent_output = """
    ## NLP Competitions on Kaggle with Prize > $5,000

    ### 1. LLM Detect AI Generated Text
    - **Prize**: $35,000
    - **URL**: https://www.kaggle.com/competitions/llm-detect-ai-generated-text
    - **Deadline**: December 2023
    - **Description**: Detect whether essays were written by students or AI.

    ### 2. CommonLit - Evaluate Student Summaries
    - **Prize**: $60,000
    - **URL**: https://www.kaggle.com/competitions/commonlit-evaluate-student-summaries
    - **Deadline**: October 2023
    - **Description**: Assess the quality of summaries written by students.

    ### 3. Fake Competition That Does Not Exist
    - **Prize**: $999,000
    - **URL**: https://www.kaggle.com/competitions/totally-fake-nlp-2099
    - **Deadline**: January 2099
    - **Description**: This is a hallucinated competition to test the validator.
    """

    report = asyncio.run(validate_agent_output(mock_agent_output))

    print("\n" + "=" * 60)
    print("📊 VALIDATION REPORT")
    print("=" * 60)
    print(report.summary)