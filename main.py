"""
main.py — Run agent, then validate its output.

Flow:
  User goal → Agent (LangGraph + MCP) → raw summary
           → Validator (web search + scrape) → ValidationReport
           → Final output: summary + trust scores
"""

import asyncio
import sys
import os
from dotenv import load_dotenv

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    print("❌ GOOGLE_API_KEY not set. Add it to .env")
    sys.exit(1)

from agent import run_agent
from validation import validate_agent_output

DEFAULT_GOAL = (
    "Go to Kaggle.com, search for NLP competitions, "
    "find all competitions with prize money above $5000," \
    "dealines in the next 3 months "
    "and summarize them with their prize amounts and deadlines."
)


async def main():
    goal = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else DEFAULT_GOAL

    print("=" * 60)
    print("🕷️  Autonomous Web Scraping Agent + Validator")
    print("=" * 60)
    print(f"Goal: {goal}\n")

    # Step 1: Run the agent
    print("⚙️  Running agent...")
    agent_summary = await run_agent(goal)

    print("\n" + "=" * 60)
    print("🤖 AGENT OUTPUT (unvalidated)")
    print("=" * 60)
    print(agent_summary)

    # Step 2: Validate the agent's output
    report = await validate_agent_output(agent_summary)

    print("\n" + "=" * 60)
    print("🛡️  VALIDATION REPORT")
    print("=" * 60)
    print(report.summary)

    # Step 3: Annotated final output
    print("\n" + "=" * 60)
    print("✅ FINAL OUTPUT (with trust scores)")
    print("=" * 60)
    for r in report.results:
        icon = {"VERIFIED": "✅", "PARTIAL": "⚠️", "LIKELY_HALLUCINATION": "❌"}.get(r.verdict, "?")
        print(f"\n{icon} {r.competition_name}  [{r.verdict} — {r.confidence_score:.0%} confidence]")
        if r.verified_url:
            print(f"   URL: {r.verified_url}")

        prize_field = r.fields.get("prize")
        if prize_field:
            if prize_field.status == "PASS":
                print(f"   Prize: {prize_field.agent_value} ✅")
            elif prize_field.status == "FAIL":
                print(f"   Prize: {prize_field.agent_value} ❌ (scraped: {prize_field.scraped_value})")
            else:
                print(f"   Prize: {prize_field.agent_value} ⚠ (unconfirmed)")

        deadline_field = r.fields.get("deadline")
        if deadline_field and deadline_field.agent_value not in ("None", "null", ""):
            print(f"   Deadline: {deadline_field.agent_value} [{deadline_field.status}]")


if __name__ == "__main__":
    asyncio.run(main())