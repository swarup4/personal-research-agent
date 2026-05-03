from __future__ import annotations

from typing import Annotated, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class Source(BaseModel):
    """One web source the agent used while researching."""

    url: str
    title: str = ""
    snippet: str = ""


class ResearchState(TypedDict):
    """LangGraph state for the research agent.

    `messages` uses the `add_messages` reducer so each node can return a list
    of new messages and LangGraph will append them to history automatically.
    """

    topic: str
    messages: Annotated[list[AnyMessage], add_messages]
    sources: NotRequired[list[Source]]
    report: NotRequired[str]


class ResearchInput(BaseModel):
    """Public input schema for invoking the graph."""

    topic: str = Field(min_length=3, description="The research topic or question")
