from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage, SystemMessage

from config import get_settings
from models.state import ResearchState
from services.llm import get_llm
from tools.mcp_tools import load_mcp_tools

REACT_SYSTEM_PROMPT = """You are a research assistant. Your job is to gather high-quality \
information about a topic so that another model can later write a structured report from \
your findings.

Tools available:
- Web search tools (Tavily) — discover URLs and read snippets for a query.
- A fetch tool — retrieve the full content of a specific URL as clean markdown.

Strategy:
1. Start with a broad web search on the topic.
2. Pick 3-6 promising sources. Prefer authoritative ones (official docs, academic, \
reputable news) over content farms.
3. Fetch the full content of the most relevant 2-4 sources.
4. If initial results are weak or off-topic, refine your query and search again.
5. Stop when you have enough diverse, credible information for a thorough report.

Hard constraints:
- You have at most {max_iterations} tool calls in total. Use them efficiently.
- You do NOT write the final report yourself. Another model handles synthesis.
- When you have enough, reply with a short plain-text message such as \
"Research complete. Gathered N sources." and make NO further tool calls.

Quality bar: a few high-quality sources beat many shallow ones."""


async def researcher_node(state: ResearchState) -> dict:
    """ReAct turn: feed history to the LLM (with tools bound) and return its next message.

    The LLM either:
      - emits tool_calls  -> graph routes to the ToolNode
      - emits plain text  -> graph routes to the summariser (loop ends)
    """
    settings = get_settings()
    tools = await load_mcp_tools()
    llm = get_llm().bind_tools(tools)

    system = SystemMessage(
        content=REACT_SYSTEM_PROMPT.format(max_iterations=settings.max_tool_iterations)
    )

    response = await llm.ainvoke([system, *state["messages"]])
    return {"messages": [response]}


def should_continue(state: ResearchState) -> Literal["tools", "summarise"]:
    """Conditional edge: route based on the last message.

    If the agent asked for tools, run them. Otherwise it's done researching — synthesise.
    """
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "summarise"
