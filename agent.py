"""
agent.py — LangGraph graph: Planner → ReAct loop → Summarizer

WHY LANGGRAPH OVER A SIMPLE CHAIN:
- Multi-step browser tasks have ~15-30 decisions with branching
- Each step depends on what the *previous* step actually found
- ReAct loop: Reason → Act (call MCP tool) → Observe → repeat
- State is carried through the whole graph, not lost between steps
"""

from typing import TypedDict, Annotated
import operator

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent

from tools import BROWSER_TOOLS

class AgentState(TypedDict):
    user_goal: str                          
    plan: str                               
    messages: Annotated[list, operator.add] 
    raw_data: str                         
    final_summary: str                  


def get_llm():
    """Gemini Flash 2.5 — fast, cheap, good at tool use."""
    return ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        temperature=0,
    )


def planner_node(state: AgentState) -> AgentState:
    """
    Breaks the user's goal into an ordered list of browser actions.
    The plan is injected as context into the ReAct loop.
    """
    llm = get_llm()

    plan_prompt = f"""You are a web browsing planner. The user wants to:

"{state['user_goal']}"

Write a clear, numbered step-by-step plan to accomplish this using a browser.
Each step should be a specific action: navigate to URL, search for X, click Y, extract Z, filter by condition, etc.
Be concrete. Max 10 steps. No code — just the plan in plain English."""

    response = llm.invoke([HumanMessage(content=plan_prompt)])
    plan = response.content

    print("\n📋 PLAN:\n", plan)

    return {
        **state,
        "plan": plan,
        "messages": [
            SystemMessage(content=f"""You are an autonomous web browsing agent.

Your goal: {state['user_goal']}

Your plan:
{plan}

Execute this plan step by step using the browser tools available to you.
After each tool call, look at the result and decide what to do next.
When you have collected all the data needed, respond with:
FINAL_DATA: [paste all the raw extracted competition data here]

Be methodical. If a step fails, try an alternative approach.""")
        ],
    }



def react_executor_node(state: AgentState) -> AgentState:
    """
    The core ReAct loop. Gemini reasons about what to do,
    calls MCP browser tools, observes results, repeats.

    This is where the real work happens.
    """
    llm = get_llm()

    react_agent = create_react_agent(
        model=llm,
        tools=BROWSER_TOOLS,
    )

    messages = state["messages"] + [
        HumanMessage(content=f"Begin executing the plan now. Goal: {state['user_goal']}")
    ]

    print("\n🤖 Starting ReAct execution loop...")

    result = react_agent.invoke(
        {"messages": messages},
        config={"recursion_limit": 30},  # max tool call iterations
    )

    # Extract all messages from the ReAct run
    new_messages = result["messages"]

    # Pull out any FINAL_DATA the agent produced
    raw_data = ""
    for msg in reversed(new_messages):
        if hasattr(msg, "content") and "FINAL_DATA:" in str(msg.content):
            raw_data = str(msg.content).split("FINAL_DATA:")[-1].strip()
            break

    # If no explicit FINAL_DATA, take the last AI message
    if not raw_data:
        for msg in reversed(new_messages):
            if isinstance(msg, AIMessage):
                raw_data = str(msg.content)
                break

    return {
        **state,
        "messages": new_messages,
        "raw_data": raw_data,
    }


# ── Node 3: Summarizer ────────────────────────────────────────────────────────

def summarizer_node(state: AgentState) -> AgentState:
    """
    Takes raw extracted data and produces a clean, structured summary.
    Filters by conditions (e.g. prize > $5000), ranks, and formats.
    """
    llm = get_llm()

    summarize_prompt = f"""The user wanted: "{state['user_goal']}"

Here is the raw data extracted from the web:

{state['raw_data']}

Now produce a clean, structured summary:
1. Filter only competitions that meet the user's criteria
2. Rank them (highest prize first if applicable)
3. For each qualifying competition, include:
   - Competition name
   - Prize amount
   - Deadline (if found)
   - Brief description (1-2 sentences)
   - URL (if found)

Format it clearly with headers. If no competitions matched the criteria, say so."""

    response = llm.invoke([HumanMessage(content=summarize_prompt)])

    print("\nSUMMARY READY")

    return {
        **state,
        "final_summary": response.content,
    }


def build_graph() -> StateGraph:
    """
    Graph: planner → react_executor → summarizer → END

    Simple linear flow. In a production version you'd add:
    - retry edges if executor fails
    - conditional branching (found data? → summarize, else → retry)
    """
    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("react_executor", react_executor_node)
    graph.add_node("summarizer", summarizer_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "react_executor")
    graph.add_edge("react_executor", "summarizer")
    graph.add_edge("summarizer", END)

    return graph.compile()


async def run_agent(goal: str) -> str:
    """Main entry point. Returns the final summary string."""
    graph = build_graph()

    initial_state: AgentState = {
        "user_goal": goal,
        "plan": "",
        "messages": [],
        "raw_data": "",
        "final_summary": "",
    }

    result = await graph.ainvoke(initial_state)
    return result["final_summary"]
