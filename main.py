"""CLI entry point. Adds src/ to sys.path so the flat layout imports cleanly."""
from __future__ import annotations

import sys
import warnings

sys.dont_write_bytecode = True

warnings.filterwarnings(
    "ignore",
    message="Pydantic serializer warnings",
    category=UserWarning,
)

import argparse
import asyncio
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from config import get_settings
from graph import build_graph

console = Console()


def _format_args(args: dict) -> str:
    parts = []
    for k, v in args.items():
        s = str(v)
        if len(s) > 60:
            s = s[:57] + "..."
        parts.append(f"{k}={s!r}")
    return ", ".join(parts)


def _print_update(node: str, update: dict) -> dict | None:
    """Render a graph update to the console. Returns the final node's payload, if any."""
    if node == "researcher":
        last = update["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            for tc in last.tool_calls:
                console.print(
                    f"  [cyan]>[/cyan] tool call  [bold]{tc['name']}[/bold]"
                    f"  [dim]({_format_args(tc['args'])})[/dim]"
                )
        else:
            text = last.content if isinstance(last.content, str) else str(last.content)
            console.print(f"  [yellow]*[/yellow] agent: {text[:240]}")
        return None

    if node == "tools":
        for msg in update["messages"]:
            if isinstance(msg, ToolMessage):
                preview = (msg.content if isinstance(msg.content, str) else str(msg.content))
                preview = preview.replace("\n", " ")[:160]
                console.print(f"  [green]<[/green] {msg.name}: [dim]{preview}...[/dim]")
        return None

    if node == "summarise":
        return update

    return None


async def run(topic: str, show_report: bool) -> None:
    settings = get_settings()
    settings.activate_langsmith()

    console.print(
        Panel.fit(
            f"[bold]Topic:[/bold] {topic}\n"
            f"[dim]deployment={settings.azure_openai_chat_deployment_name}  "
            f"max_iter={settings.max_tool_iterations}[/dim]",
            title="Personal Research Agent",
            border_style="blue",
        )
    )

    graph = await build_graph()

    initial_state = {
        "topic": topic,
        "messages": [HumanMessage(content=f"Research topic: {topic}")],
    }
    config = {"recursion_limit": settings.max_tool_iterations * 2 + 6}

    final_payload: dict | None = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        async for chunk in graph.astream(initial_state, config=config, stream_mode="updates"):
            for node, update in chunk.items():
                payload = _print_update(node, update)
                if payload is not None:
                    final_payload = payload

    if final_payload is None:
        console.print("[red]No report produced.[/red]")
        return

    sources = final_payload.get("sources", [])
    console.print(f"\n[green]done[/green]  [dim]({len(sources)} sources)[/dim]")

    if show_report:
        console.rule("[bold]Report[/bold]")
        console.print(Markdown(final_payload["report"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Personal Research Agent")
    parser.add_argument("topic", help="Research topic or question (quote it if it has spaces)")
    parser.add_argument(
        "--show", action="store_true", help="Render the report to the terminal after writing"
    )
    args = parser.parse_args()
    asyncio.run(run(args.topic, show_report=args.show))


if __name__ == "__main__":
    main()
