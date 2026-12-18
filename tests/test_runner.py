from unittest.mock import AsyncMock, MagicMock

import pytest

from invoice_pipeline.util.reconciliation import ReconciliationIssue
from invoice_pipeline.workflow import runner
from invoice_pipeline.workflow.state import ExtractionRecord


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _fake_graph(final_state: dict) -> MagicMock:
    graph = MagicMock()
    graph.ainvoke = AsyncMock(return_value=final_state)
    return graph


def _record(
    invoice=None, parse_error=None, extractor="specialist", issues=()
) -> ExtractionRecord:
    return ExtractionRecord(
        extractor=extractor,
        model="m",
        trigger="initial",
        invoice=invoice,
        parse_error=parse_error,
        raw_output=None,
        issues=list(issues),
    )


@pytest.mark.anyio
async def test_run_extraction_reports_complete_when_an_invoice_is_selected(
    monkeypatch,
):
    graph = _fake_graph({"extractions": [_record(invoice=MagicMock())], "selected": 0})
    monkeypatch.setattr(runner, "graph", graph)

    result = await runner.run_extraction(job_id=1, img=b"image-bytes", trace_id=None)

    assert result.status == "complete"
    assert result.error is None


@pytest.mark.anyio
async def test_run_extraction_seeds_every_key_the_nodes_read(monkeypatch):
    # LangGraph state only holds keys someone wrote: an unseeded key is a KeyError mid-graph
    graph = _fake_graph({"extractions": [_record(invoice=MagicMock())], "selected": 0})
    monkeypatch.setattr(runner, "graph", graph)

    await runner.run_extraction(job_id=42, img=b"\x89PNG...", trace_id="t1")

    assert graph.ainvoke.await_args.kwargs["input"] == {
        "job_id": 42,
        "image": b"\x89PNG...",
        "extractions": [],
        "selected": None,
        "trace_id": "t1",
    }


@pytest.mark.anyio
async def test_run_extraction_reports_failure_with_joined_parse_errors(monkeypatch):
    graph = _fake_graph(
        {
            "extractions": [
                _record(parse_error="invalid_output: not json"),
                _record(parse_error="rejected_input: 400"),
            ],
            "selected": None,
        }
    )
    monkeypatch.setattr(runner, "graph", graph)

    result = await runner.run_extraction(job_id=1, img=b"image-bytes", trace_id=None)

    assert result.status == "extraction_failed"
    assert result.error == "invalid_output: not json; rejected_input: 400"
    assert result.final_extractor is None
    assert result.issue_count is None


@pytest.mark.anyio
async def test_run_extraction_reports_the_selected_records_extractor_and_issues(
    monkeypatch,
):
    issue = ReconciliationIssue(category="mismatch", message="totals differ")
    graph = _fake_graph(
        {
            "extractions": [
                _record(parse_error="invalid_output: not json"),
                _record(invoice=MagicMock(), extractor="frontier", issues=[issue] * 2),
            ],
            # the second record: reading the first would report the failed specialist
            "selected": 1,
        }
    )
    monkeypatch.setattr(runner, "graph", graph)

    result = await runner.run_extraction(job_id=1, img=b"image-bytes", trace_id=None)

    assert result.final_extractor == "frontier"
    assert result.issue_count == 2
