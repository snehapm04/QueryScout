# QueryScout

QueryScout is an autonomous web-research agent that can answer general user queries by browsing the web, summarizing findings, and validating the results against independent web evidence.

## What this project does

This project combines:
- a LangGraph-based reasoning agent,
- an MCP browser tool layer powered by Playwright,
- an independent validator that cross-checks extracted claims with search and scraping.

The goal is to produce a trustworthy summary for any topic, such as:
- key facts,
- relevant links,
- supporting evidence,
- and confidence/verification scores for the extracted information.

## Key features

- Autonomous browsing and extraction using a ReAct-style agent loop
- Independent validation of extracted facts using web search + scraping
- Trust scoring for each extracted result
- Simple CLI entry point for running the full pipeline

## Project structure

- `main.py` — CLI entry point for running the agent and validation flow
- `agent.py` — planner + ReAct executor + summarizer using LangGraph
- `mcp_server.py` — FastMCP browser tool server
- `tools.py` — LangChain wrappers around MCP browser tools
- `validation.py` — validation and confidence scoring layer
- `requirements.txt` — Python dependencies

## Requirements

Make sure you have:
- Python 3.10+
- Google Gemini API access (`GOOGLE_API_KEY`)
- Playwright browser binaries installed

## Setup

1. Create and activate a virtual environment
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

3. Install Playwright browsers
   ```bash
   playwright install
   ```

4. Add your environment variable
   Create a `.env` file with:
   ```env
   GOOGLE_API_KEY=your_google_api_key_here
   ```

## Run the project

From the project root:

```bash
python main.py
```

You can also pass a custom goal as a command-line argument:

```bash
python main.py "Find the latest AI tools for research and summarize the top 5 options"
```
# QueryScout
