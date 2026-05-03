from __future__ import annotations

from pydantic import BaseModel, Field

from models.state import Source


class ResearchRequest(BaseModel):
    topic: str = Field(min_length=3, description="Research topic or question")


class ResearchResponse(BaseModel):
    topic: str
    report: str
    sources: list[Source]
