"""The research agent: plan -> research -> synthesize.

Each stage is a separate, inspectable Claude call rather than one opaque
tool-use loop. That's a deliberate choice, not incidental structure: it gives
the orchestration code (this file) real decision points — how many
sub-questions to spawn, what counts as a usable research note, how citations
get attached to the final claims — instead of leaving all of that to a single
black-box request.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import anthropic

from .tools import RESEARCH_TOOLS

DEFAULT_MODEL = "claude-sonnet-5"
MAX_SUBQUESTIONS = 4

ProgressFn = Callable[[str], None]


def _noop(_: str) -> None:
    pass


@dataclass
class Citation:
    url: str
    title: str = ""


@dataclass
class ResearchNote:
    sub_question: str
    answer: str
    citations: List[Citation] = field(default_factory=list)


@dataclass
class Report:
    question: str
    sub_questions: List[str]
    notes: List[ResearchNote]
    answer: str
    citations: List[dict] = field(default_factory=list)


PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "sub_questions": {
            "type": "array",
            "items": {"type": "string"},
        }
    },
    "required": ["sub_questions"],
    "additionalProperties": False,
}

SYNTHESIS_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "url": {"type": "string"},
                },
                "required": ["claim", "url"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["answer", "citations"],
    "additionalProperties": False,
}


def plan(
    client: anthropic.Anthropic,
    question: str,
    model: str = DEFAULT_MODEL,
    max_subquestions: int = MAX_SUBQUESTIONS,
) -> List[str]:
    """Break a question into independently-researchable sub-questions.

    Falls back to the original question as a single sub-question if the
    model returns something empty or malformed - a research agent should
    degrade to "just answer it" rather than fail outright on a planning hiccup.
    """
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=(
            "You break a research question into 2-4 independent "
            "sub-questions that together let you answer it thoroughly. "
            "Each sub-question should be answerable via a web search. "
            "Don't split a question that's already narrow and factual."
        ),
        output_config={"format": {"type": "json_schema", "schema": PLAN_SCHEMA}},
        messages=[{"role": "user", "content": question}],
    )
    text = next((b.text for b in response.content if b.type == "text"), "")
    try:
        data = json.loads(text)
        sub_questions = [q.strip() for q in data.get("sub_questions", []) if q.strip()]
    except (json.JSONDecodeError, AttributeError):
        sub_questions = []

    if not sub_questions:
        return [question]
    return sub_questions[:max_subquestions]


def research(
    client: anthropic.Anthropic,
    sub_question: str,
    model: str = DEFAULT_MODEL,
) -> ResearchNote:
    """Answer one sub-question using live web search + fetch, capturing sources."""
    response = client.messages.create(
        model=model,
        max_tokens=1536,
        system=(
            "Research this question using web search and fetch. Answer "
            "concisely and only from what you find - do not rely on prior "
            "knowledge for facts that could be outdated. If sources "
            "disagree, say so."
        ),
        tools=RESEARCH_TOOLS,
        messages=[{"role": "user", "content": sub_question}],
    )

    answer = "\n".join(b.text for b in response.content if b.type == "text").strip()
    citations = _extract_citations(response.content)
    return ResearchNote(sub_question=sub_question, answer=answer, citations=citations)


def _extract_citations(content_blocks) -> List[Citation]:
    seen = set()
    citations = []
    for block in content_blocks:
        if block.type != "web_search_tool_result":
            continue
        results = getattr(block, "content", None)
        if not isinstance(results, list):
            continue
        for result in results:
            url = getattr(result, "url", None)
            if not url or url in seen:
                continue
            seen.add(url)
            citations.append(Citation(url=url, title=getattr(result, "title", "") or ""))
    return citations


def synthesize(
    client: anthropic.Anthropic,
    question: str,
    notes: List[ResearchNote],
    model: str = DEFAULT_MODEL,
) -> Report:
    """Combine research notes into one answer with claim-level citations."""
    notes_text = "\n\n".join(
        f"Sub-question: {n.sub_question}\n"
        f"Findings: {n.answer}\n"
        f"Sources: {', '.join(c.url for c in n.citations) or 'none found'}"
        for n in notes
    )

    response = client.messages.create(
        model=model,
        max_tokens=2048,
        system=(
            "Synthesize these research notes into a single answer to the "
            "original question. Every factual claim in your answer must "
            "have a matching entry in `citations` pointing at the source "
            "URL that supports it. If the notes don't fully answer the "
            "question, say what's missing rather than guessing."
        ),
        output_config={"format": {"type": "json_schema", "schema": SYNTHESIS_SCHEMA}},
        messages=[
            {
                "role": "user",
                "content": f"Original question: {question}\n\nResearch notes:\n{notes_text}",
            }
        ],
    )
    text = next((b.text for b in response.content if b.type == "text"), "")
    data = json.loads(text)

    return Report(
        question=question,
        sub_questions=[n.sub_question for n in notes],
        notes=notes,
        answer=data["answer"],
        citations=data.get("citations", []),
    )


def run(
    client: anthropic.Anthropic,
    question: str,
    model: str = DEFAULT_MODEL,
    progress: Optional[ProgressFn] = None,
) -> Report:
    """Run the full plan -> research -> synthesize pipeline."""
    emit = progress or _noop

    emit(f"Planning research for: {question}")
    sub_questions = plan(client, question, model=model)
    emit(f"  {len(sub_questions)} sub-question(s): " + "; ".join(sub_questions))

    notes = []
    for i, sq in enumerate(sub_questions, 1):
        emit(f"Researching ({i}/{len(sub_questions)}): {sq}")
        note = research(client, sq, model=model)
        emit(f"  found {len(note.citations)} source(s)")
        notes.append(note)

    emit("Synthesizing final answer...")
    report = synthesize(client, question, notes, model=model)
    emit("Done.")
    return report
