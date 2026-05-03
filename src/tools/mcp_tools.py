from __future__ import annotations

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from config import get_settings


def server_config() -> dict[str, dict]:
    """Build the MultiServerMCPClient config from settings.

    Two stdio MCP servers:
      - tavily : web_search via Tavily (Node, npx)
      - fetch  : URL -> clean markdown via official mcp-server-fetch (Python, uvx)
    """
    settings = get_settings()
    return {
        "tavily": {
            "command": "npx",
            "args": ["-y", "tavily-mcp@latest"],
            "transport": "stdio",
            "env": {
                "TAVILY_API_KEY": settings.tavily_api_key.get_secret_value(),
            },
        },
        "fetch": {
            "command": "uvx",
            "args": ["mcp-server-fetch"],
            "transport": "stdio",
        },
    }


_client: MultiServerMCPClient | None = None


def get_mcp_client() -> MultiServerMCPClient:
    """Lazy singleton — one client process pair per Python process."""
    global _client
    if _client is None:
        _client = MultiServerMCPClient(server_config())  # pyright: ignore[reportArgumentType]
    return _client


async def load_mcp_tools() -> list[BaseTool]:
    """Spin up the MCP servers and return their tools as LangChain tools.

    The returned tools can be bound directly with `model.bind_tools(tools)`
    or passed to a `ToolNode`. LangGraph will route tool calls back through
    the same client.
    """
    client = get_mcp_client()
    return await client.get_tools()
