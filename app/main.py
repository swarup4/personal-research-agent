"""FastAPI entry point. Mirrors main.py's sys.path trick so src/ imports resolve."""
from __future__ import annotations

import sys
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

sys.dont_write_bytecode = True
warnings.filterwarnings(
    "ignore",
    message="Pydantic serializer warnings",
    category=UserWarning,
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from collections.abc import AsyncIterator

from fastapi import FastAPI

from config import get_settings
from graph import build_graph

from app.routers import research


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    settings.activate_langsmith()
    app.state.graph = await build_graph()
    yield


app = FastAPI(
    title="Personal Research Agent API",
    description="HTTP wrapper around the LangGraph research agent.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(research.router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
