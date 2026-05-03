from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from models.state import ResearchState, Source
from services.llm import get_llm

SUMMARISER_SYSTEM_PROMPT = """You are a senior research writer. You will be given a \
research topic and a transcript of an automated research session — a sequence of search \
queries, search results, and fetched page contents.

Produce a thorough, well-structured markdown report on the topic.

Structure (in this order):
1. `# <Title>` — concise, descriptive title.
2. `## TL;DR` — 2-3 sentences answering the topic directly.
3. `## Key findings` — 4-8 bullet points of the most important takeaways. Use inline \
citations like `[1]`, `[2]` that match the `sources` you return.
4. Two to four `## <Theme>` sections covering the topic in depth. Use inline citations.
5. `## Open questions / caveats` — what the sources disagreed on, what was thin, what \
the reader should still verify.

Rules:
- Cite claims. Every non-trivial factual claim should carry an inline `[n]` citation.
- Numbered citations correspond to the `sources` list you return, in the order you list \
them there. `[1]` = `sources[0]`, etc.
- Do NOT add a "Sources" section yourself — one will be appended from the structured \
`sources` field you return.
- Only include sources you actually cite. Drop anything irrelevant from the transcript.
- If the research is thin or contradictory, say so explicitly. Do not paper over gaps.
- Write in clear, neutral prose. No hype, no filler."""


class ReportOutput(BaseModel):
    """Structured output the summariser returns."""

    report: str = Field(description="The full markdown report body, without a Sources section.")
    sources: list[Source] = Field(
        description="Sources cited in the report, in citation order ([1] = sources[0])."
    )


async def summariser_node(state: ResearchState) -> dict:
    """Synthesise the research transcript into a structured markdown report."""
    llm = get_llm().with_structured_output(ReportOutput)

    system = SystemMessage(content=SUMMARISER_SYSTEM_PROMPT)
    handoff = HumanMessage(
        content=(
            f"Topic: {state['topic']}\n\n"
            "Below is the research transcript. Synthesise it into the structured report."
        )
    )

    result: ReportOutput = await llm.ainvoke([system, handoff, *state["messages"]])  # type: ignore[assignment]

    return {
        "report": result.report,
        "sources": result.sources,
    }
