from __future__ import annotations

import warnings

from fastapi import APIRouter, HTTPException, Request
from langchain_core.messages import HumanMessage

from app.schemas import ResearchRequest, ResearchResponse
from config import get_settings

router = APIRouter(tags=["research"])


@router.post("/research", response_model=ResearchResponse)
async def run_research(payload: ResearchRequest, request: Request) -> ResearchResponse:
    graph = request.app.state.graph
    settings = get_settings()

    initial_state = {
        "topic": payload.topic,
        "messages": [HumanMessage(content=f"Research topic: {payload.topic}")],
    }
    config = {"recursion_limit": settings.max_tool_iterations * 2 + 6}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        final_state = await graph.ainvoke(initial_state, config=config)

    report = final_state.get("report")
    if report is None:
        raise HTTPException(status_code=500, detail="Agent finished without producing a report")

    return ResearchResponse(
        topic=payload.topic,
        report=report,
        sources=final_state.get("sources", []),
    )
