from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from agents.researcher import researcher_node, should_continue
from agents.summariser import summariser_node
from models.state import ResearchState
from tools.mcp_tools import load_mcp_tools


async def build_graph() -> CompiledStateGraph:
    """Compile the research agent graph.

    Async because ToolNode needs the actual MCP tool list at construction time,
    and loading those tools spawns the MCP subprocesses.
    """
    tools = await load_mcp_tools()

    graph: StateGraph = StateGraph(ResearchState)
    graph.add_node("researcher", researcher_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("summarise", summariser_node)

    graph.add_edge(START, "researcher")
    graph.add_conditional_edges(
        "researcher",
        should_continue,
        {"tools": "tools", "summarise": "summarise"},
    )
    graph.add_edge("tools", "researcher")
    graph.add_edge("summarise", END)

    return graph.compile()
