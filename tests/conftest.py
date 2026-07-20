"""Shared test fixtures.

Mocks the Claude API calls; everything else (parsing, citation extraction,
orchestration order) runs for real.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def _web_search_result_block(urls_and_titles) -> SimpleNamespace:
    content = [
        SimpleNamespace(url=url, title=title) for url, title in urls_and_titles
    ]
    return SimpleNamespace(type="web_search_tool_result", content=content)


@pytest.fixture
def make_response():
    """Build a fake Anthropic response with the given content blocks."""

    def _make(*blocks):
        return SimpleNamespace(content=list(blocks))

    return _make


@pytest.fixture
def text_block():
    return _text_block


@pytest.fixture
def search_result_block():
    return _web_search_result_block


@pytest.fixture
def json_block():
    def _make(data: dict):
        return _text_block(json.dumps(data))

    return _make
