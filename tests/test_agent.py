"""Tests for the plan -> research -> synthesize pipeline.

The Claude client is a Mock; every assertion is about what our own code does
with its responses (parsing, fallback behavior, citation extraction, call
ordering) - not about what Claude says.
"""

from unittest.mock import MagicMock, call

import pytest

from groundtruth.agent import Citation, ResearchNote, plan, research, run, synthesize


class TestPlan:
    def test_parses_subquestions_from_structured_output(self, json_block, make_response):
        client = MagicMock()
        client.messages.create.return_value = make_response(
            json_block({"sub_questions": ["When was X founded?", "Who leads X today?"]})
        )

        result = plan(client, "Tell me about X")

        assert result == ["When was X founded?", "Who leads X today?"]

    def test_falls_back_to_original_question_on_empty_list(self, json_block, make_response):
        client = MagicMock()
        client.messages.create.return_value = make_response(json_block({"sub_questions": []}))

        result = plan(client, "What is the capital of France?")

        assert result == ["What is the capital of France?"]

    def test_falls_back_to_original_question_on_malformed_json(self, text_block, make_response):
        client = MagicMock()
        client.messages.create.return_value = make_response(text_block("not valid json"))

        result = plan(client, "What is the capital of France?")

        assert result == ["What is the capital of France?"]

    def test_clamps_to_max_subquestions(self, json_block, make_response):
        client = MagicMock()
        client.messages.create.return_value = make_response(
            json_block({"sub_questions": [f"q{i}" for i in range(10)]})
        )

        result = plan(client, "broad question", max_subquestions=4)

        assert len(result) == 4

    def test_strips_whitespace_and_drops_blank_entries(self, json_block, make_response):
        client = MagicMock()
        client.messages.create.return_value = make_response(
            json_block({"sub_questions": ["  real question  ", "", "   "]})
        )

        result = plan(client, "x")

        assert result == ["real question"]


class TestResearch:
    def test_extracts_citations_from_search_results(
        self, text_block, search_result_block, make_response
    ):
        client = MagicMock()
        client.messages.create.return_value = make_response(
            search_result_block([("https://a.com", "Source A"), ("https://b.com", "Source B")]),
            text_block("The answer is 42."),
        )

        note = research(client, "What is the answer?")

        assert note.answer == "The answer is 42."
        assert len(note.citations) == 2
        assert note.citations[0] == Citation(url="https://a.com", title="Source A")

    def test_dedupes_repeated_urls_across_multiple_search_calls(
        self, text_block, search_result_block, make_response
    ):
        client = MagicMock()
        client.messages.create.return_value = make_response(
            search_result_block([("https://a.com", "Source A")]),
            search_result_block([("https://a.com", "Source A"), ("https://c.com", "Source C")]),
            text_block("answer"),
        )

        note = research(client, "q")

        assert [c.url for c in note.citations] == ["https://a.com", "https://c.com"]

    def test_no_citations_when_search_finds_nothing(self, text_block, make_response):
        client = MagicMock()
        client.messages.create.return_value = make_response(text_block("no reliable source found"))

        note = research(client, "q")

        assert note.citations == []
        assert note.answer == "no reliable source found"


class TestSynthesize:
    def test_builds_report_with_citations(self, json_block, make_response):
        client = MagicMock()
        client.messages.create.return_value = make_response(
            json_block(
                {
                    "answer": "X was founded in 2021 and is led by Y.",
                    "citations": [
                        {"claim": "founded in 2021", "url": "https://a.com"},
                        {"claim": "led by Y", "url": "https://b.com"},
                    ],
                }
            )
        )
        notes = [ResearchNote(sub_question="q1", answer="found stuff", citations=[])]

        report = synthesize(client, "Tell me about X", notes)

        assert report.answer == "X was founded in 2021 and is led by Y."
        assert len(report.citations) == 2
        assert report.question == "Tell me about X"


class TestRun:
    def test_orchestrates_plan_then_research_per_subquestion_then_synthesize(
        self, json_block, text_block, make_response
    ):
        client = MagicMock()
        client.messages.create.side_effect = [
            make_response(json_block({"sub_questions": ["sub1", "sub2"]})),  # plan
            make_response(text_block("answer to sub1")),  # research sub1
            make_response(text_block("answer to sub2")),  # research sub2
            make_response(json_block({"answer": "final", "citations": []})),  # synthesize
        ]

        report = run(client, "original question")

        assert client.messages.create.call_count == 4
        assert report.sub_questions == ["sub1", "sub2"]
        assert report.answer == "final"

    def test_reports_progress_through_callback(self, json_block, text_block, make_response):
        client = MagicMock()
        client.messages.create.side_effect = [
            make_response(json_block({"sub_questions": ["sub1"]})),
            make_response(text_block("answer")),
            make_response(json_block({"answer": "final", "citations": []})),
        ]
        messages = []

        run(client, "q", progress=messages.append)

        assert any("Planning" in m for m in messages)
        assert any("Synthesizing" in m for m in messages)
        assert any("Done" in m for m in messages)

    def test_single_subquestion_makes_three_calls_not_four(self, json_block, text_block, make_response):
        """A narrow question shouldn't be padded into extra sub-questions."""
        client = MagicMock()
        client.messages.create.side_effect = [
            make_response(json_block({"sub_questions": ["only one"]})),
            make_response(text_block("answer")),
            make_response(json_block({"answer": "final", "citations": []})),
        ]

        run(client, "What year did the Berlin Wall fall?")

        assert client.messages.create.call_count == 3
