from contextlib import asynccontextmanager
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import anthropic
import httpx
import openai
import pytest

from invoice_pipeline.workflow import extractors, nodes, runner
from invoice_pipeline.workflow.extractors import (
    ExtractionResult,
    FrontierExtractor,
    SpecialistExtractor,
)
from invoice_pipeline.workflow.graph import build_graph
from invoice_pipeline.workflow.state import ExtractionRecord
from invoice_pipeline.schema import Invoice, LineItem


def _invoice(**overrides) -> Invoice:
    defaults = dict(
        document_type="receipt",
        currency="USD",
        invoice_number="INV-1",
        grand_total=Decimal("100"),
        subtotal=Decimal("100"),
        line_items=[
            LineItem(
                description="Item",
                quantity=Decimal("1"),
                unit_price=Decimal("100"),
                line_total=Decimal("100"),
            ),
        ],
    )
    defaults.update(overrides)
    return Invoice(**defaults)


def _unreconciled_invoice() -> Invoice:
    # parses fine, but line items (100) don't add up to the grand total (500)
    return _invoice(grand_total=Decimal("500"))


class _FakeExtractor:
    # records calls so tests can count paid frontier calls
    def __init__(self, result: ExtractionResult | None = None):
        self.result = result
        self.calls = []

    async def extract_invoice(self, img: bytes) -> ExtractionResult:
        self.calls.append(img)
        return self.result


def _extracted(invoice: Invoice, model: str = "fake-model") -> ExtractionResult:
    return ExtractionResult(
        invoice=invoice,
        parse_error=None,
        model_name=model,
        raw_output=invoice.model_dump_json(),
    )


def _failed(parse_error: str, model: str = "fake-model") -> ExtractionResult:
    return ExtractionResult(
        invoice=None, parse_error=parse_error, model_name=model, raw_output="garbage"
    )


def _build(specialist_result=None, frontier_result=None):
    specialist = _FakeExtractor(specialist_result)
    frontier = _FakeExtractor(frontier_result)
    return build_graph(specialist=specialist, frontier=frontier), specialist, frontier


def _initial_state(**overrides):
    # mirrors run_extraction's input; the run_extraction tests below catch drift
    state = {
        "job_id": 1,
        "image": b"image-bytes",
        "extractions": [],
        "selected": None,
        "trace_id": None,
    }
    state.update(overrides)
    return state


# the longest legitimate path is 4 node steps; a runaway loop fails fast
_LOOP_GUARD = {"recursion_limit": 12}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def persisted(monkeypatch, duplicates):
    # a sentinel session: any operation that isn't faked fails loudly instead of hitting a real DB
    @asynccontextmanager
    async def _no_db():
        yield object()

    monkeypatch.setattr(nodes, "session_factory", _no_db)

    calls = []

    async def _write_extractions(session, job_id, extractions):
        calls.append({"job_id": job_id, "rows": extractions})

    monkeypatch.setattr(nodes, "write_extractions", _write_extractions)
    return calls


def _rows(persisted) -> list:
    assert len(persisted) == 1, "the graph must persist exactly once per run"
    return persisted[0]["rows"]


def _final(rows) -> list:
    return [r for r in rows if r.is_final]


def _issue_messages(row) -> list[str]:
    return [issue["message"] for issue in row.issues]


@pytest.fixture
def duplicates(monkeypatch):
    # set "approved" / "pending" to make the duplicate lookups match; calls are recorded
    state = {"approved": None, "pending": None, "pending_calls": []}

    async def _find_duplicate(session, invoice_number, vendor_name):
        return state["approved"]

    async def _find_pending_duplicate(
        session, invoice_number, vendor_name, exclude_job_id
    ):
        state["pending_calls"].append(exclude_job_id)
        return state["pending"]

    monkeypatch.setattr(nodes, "find_duplicate", _find_duplicate)
    monkeypatch.setattr(nodes, "find_pending_duplicate", _find_pending_duplicate)
    return state


# --- one test per path through the graph ------------------------------------


@pytest.mark.anyio
async def test_specialist_success_persists_one_final_row(persisted):
    graph, _, frontier = _build(specialist_result=_extracted(_invoice()))

    result = await graph.ainvoke(_initial_state(), config=_LOOP_GUARD)

    assert frontier.calls == []
    assert result["selected"] == 0
    rows = _rows(persisted)
    assert [(r.extractor, r.trigger, r.is_final) for r in rows] == [
        ("specialist", "initial", True)
    ]
    assert rows[0].issues == []
    assert persisted[0]["job_id"] == 1


@pytest.mark.anyio
async def test_specialist_parse_failure_falls_back_to_frontier(persisted):
    graph, _, frontier = _build(
        specialist_result=_failed("invalid_output: not valid json"),
        frontier_result=_extracted(_invoice()),
    )

    result = await graph.ainvoke(_initial_state(), config=_LOOP_GUARD)

    assert len(frontier.calls) == 1
    assert result["selected"] == 1
    rows = _rows(persisted)
    assert [(r.extractor, r.trigger, r.is_final) for r in rows] == [
        ("specialist", "initial", False),
        ("frontier", "parse_fallback", True),
    ]
    # the failed attempt is kept with its error and raw output, for metrics and training
    assert rows[0].invoice_data is None
    assert rows[0].parse_error == "invalid_output: not valid json"
    assert rows[0].raw_output == "garbage"


@pytest.mark.anyio
async def test_total_failure_still_persists_every_attempt_with_none_final(persisted):
    graph, _, frontier = _build(
        specialist_result=_failed("invalid_output: not valid json"),
        frontier_result=_failed("invalid_output: frontier boom"),
    )

    result = await graph.ainvoke(_initial_state(), config=_LOOP_GUARD)

    assert len(frontier.calls) == 1
    assert result["selected"] is None
    rows = _rows(persisted)
    assert [(r.extractor, r.parse_error) for r in rows] == [
        ("specialist", "invalid_output: not valid json"),
        ("frontier", "invalid_output: frontier boom"),
    ]
    assert _final(rows) == []
    # no record parsed, so there is nothing to reconcile and no issue to invent
    assert all(r.issues == [] for r in rows)


@pytest.mark.anyio
async def test_mismatch_goes_to_review_without_a_frontier_call(persisted):
    # a mismatch can be the document's own: only the reviewer can tell
    specialist_invoice = _unreconciled_invoice()
    graph, _, frontier = _build(
        specialist_result=_extracted(specialist_invoice),
        frontier_result=_extracted(_invoice()),
    )

    result = await graph.ainvoke(_initial_state(), config=_LOOP_GUARD)

    assert frontier.calls == []
    assert result["selected"] == 0
    rows = _rows(persisted)
    assert [(r.extractor, r.trigger, r.is_final) for r in rows] == [
        ("specialist", "initial", True)
    ]
    # the printed values reach the reviewer unchanged, with the issue attached
    assert rows[0].invoice_data == specialist_invoice.model_dump(mode="json")
    assert any("Grand total computation" in m for m in _issue_messages(rows[0]))


@pytest.mark.anyio
async def test_frontier_fallback_with_issues_is_not_called_again(persisted):
    graph, _, frontier = _build(
        specialist_result=_failed("invalid_output: not valid json"),
        frontier_result=_extracted(_unreconciled_invoice()),
    )

    await graph.ainvoke(_initial_state(), config=_LOOP_GUARD)

    assert frontier.calls == [b"image-bytes"]
    rows = _rows(persisted)
    assert _final(rows) == [rows[1]]
    assert len(rows[1].issues) == 1


@pytest.mark.anyio
async def test_persisted_rows_carry_model_name_and_json_safe_payloads(persisted):
    graph, _, _ = _build(
        specialist_result=_failed("invalid_output: x", model="qwen-ft"),
        frontier_result=_extracted(_unreconciled_invoice(), model="claude-test"),
    )

    await graph.ainvoke(_initial_state(job_id=7), config=_LOOP_GUARD)

    rows = _rows(persisted)
    assert [r.model for r in rows] == ["qwen-ft", "claude-test"]
    assert all(r.job_id == 7 for r in rows)
    # Decimal must be serialized for the JSON column
    assert rows[1].invoice_data["grand_total"] == "500"
    assert rows[1].issues[0]["category"] == "mismatch"
    # write_extractions numbers the run; the node must not guess it
    assert all(r.run is None for r in rows)


@pytest.mark.anyio
@pytest.mark.parametrize("trace_id", ["a" * 32, None])
async def test_every_persisted_row_carries_the_runs_trace_id(persisted, trace_id):
    graph, _, _ = _build(
        specialist_result=_failed("invalid_output: x", model="qwen-ft"),
        frontier_result=_extracted(_unreconciled_invoice(), model="claude-test"),
    )

    await graph.ainvoke(_initial_state(trace_id=trace_id), config=_LOOP_GUARD)

    assert [r.trace_id for r in _rows(persisted)] == [trace_id, trace_id]


# --- issues are for the reviewer, never a reason to call the frontier -------


@pytest.mark.anyio
async def test_duplicate_specialist_extraction_skips_the_frontier(
    duplicates, persisted
):
    graph, _, frontier = _build(specialist_result=_extracted(_invoice()))

    duplicates["approved"] = MagicMock(id=42, job_id=7)

    await graph.ainvoke(_initial_state(), config=_LOOP_GUARD)

    assert frontier.calls == []
    rows = _rows(persisted)
    assert [i["category"] for i in rows[0].issues] == ["duplicate"]
    # names the job, not the ledger entry id: the UI is job-centric
    assert "already in the ledger (job 7)" in rows[0].issues[0]["message"]


@pytest.mark.anyio
async def test_duplicate_after_frontier_fallback_is_attached_to_the_frontier_row(
    duplicates, persisted
):
    graph, _, frontier = _build(
        specialist_result=_failed("invalid_output: not valid json"),
        frontier_result=_extracted(_invoice()),
    )

    duplicates["approved"] = MagicMock(id=42, job_id=7)

    await graph.ainvoke(_initial_state(), config=_LOOP_GUARD)

    assert len(frontier.calls) == 1
    rows = _rows(persisted)
    assert rows[0].issues == []
    assert [i["category"] for i in rows[1].issues] == ["duplicate"]


@pytest.mark.anyio
async def test_pending_duplicate_is_flagged_without_a_frontier_call(
    duplicates, persisted
):
    graph, _, frontier = _build(specialist_result=_extracted(_invoice()))
    duplicates["pending"] = 5

    await graph.ainvoke(_initial_state(job_id=9), config=_LOOP_GUARD)

    assert frontier.calls == []
    [issue] = _rows(persisted)[0].issues
    assert issue["category"] == "duplicate"
    assert "also waiting for review (job 5)" in issue["message"]
    # the job being validated is excluded, or a re-run would match itself
    assert duplicates["pending_calls"] == [9]


@pytest.mark.anyio
async def test_an_approved_duplicate_wins_over_a_pending_one(duplicates, persisted):
    graph, _, _ = _build(specialist_result=_extracted(_invoice()))
    duplicates["approved"] = MagicMock(id=42, job_id=7)
    duplicates["pending"] = 5

    await graph.ainvoke(_initial_state(), config=_LOOP_GUARD)

    [issue] = _rows(persisted)[0].issues
    assert "already in the ledger (job 7)" in issue["message"]
    # the pending lookup is skipped once the ledger already matched
    assert duplicates["pending_calls"] == []


@pytest.mark.anyio
async def test_receipt_without_a_subtotal_skips_the_frontier(persisted):
    graph, _, frontier = _build(specialist_result=_extracted(_invoice(subtotal=None)))

    await graph.ainvoke(_initial_state(), config=_LOOP_GUARD)

    assert frontier.calls == []
    assert [i["category"] for i in _rows(persisted)[0].issues] == ["unverifiable"]


@pytest.mark.anyio
async def test_mismatch_alongside_a_duplicate_reports_both(duplicates, persisted):
    graph, _, frontier = _build(specialist_result=_extracted(_unreconciled_invoice()))
    duplicates["approved"] = MagicMock(id=42, job_id=7)

    await graph.ainvoke(_initial_state(), config=_LOOP_GUARD)

    assert frontier.calls == []
    [row] = _rows(persisted)
    assert [i["category"] for i in row.issues] == ["mismatch", "duplicate"]


# --- wiring ------------------------------------------------------------------


def _paths(edges: dict[str, list[str]], node: str = "__start__", seen=()):
    assert node not in seen, f"the graph loops back to {node}"
    if node == "__end__":
        yield [*seen, node]
    for target in edges.get(node, []):
        yield from _paths(edges, target, (*seen, node))


def test_every_path_persists_right_before_the_end():
    # LangGraph accepts a missing edge: the run just ends early, saving nothing
    graph, _, _ = _build()
    drawn = graph.get_graph()
    edges: dict[str, list[str]] = {}
    for edge in drawn.edges:
        edges.setdefault(edge.source, []).append(edge.target)

    paths = list(_paths(edges))

    assert len(paths) == 2
    assert all(path[-2:] == ["persist_extractions", "__end__"] for path in paths)
    # and no node is left unreachable
    assert {node for path in paths for node in path} == set(drawn.nodes)


# --- routers and nodes in isolation -----------------------------------------


def _record(invoice=None) -> ExtractionRecord:
    return ExtractionRecord(
        extractor="specialist",
        model="m",
        trigger="initial",
        invoice=invoice,
        parse_error=None if invoice is not None else "invalid_output: x",
        raw_output=None,
    )


def test_route_after_parsing_treats_index_zero_as_a_success():
    # 0 is falsy: a truthiness check here would pay for a frontier call on every good parse
    state = _initial_state(extractions=[_record(invoice=_invoice())], selected=0)

    assert nodes.route_after_parsing(state) == "success"


def test_route_after_parsing_falls_back_when_nothing_is_selected():
    state = _initial_state(extractions=[_record()], selected=None)

    assert nodes.route_after_parsing(state) == "needs_fallback"


@pytest.mark.anyio
async def test_validate_reconcile_returns_no_update_when_nothing_is_selected():
    state = _initial_state(extractions=[_record()], selected=None)

    assert await nodes.validate_reconcile(state) == {}


@pytest.mark.anyio
async def test_validate_reconcile_does_not_mutate_the_incoming_state():
    original = _record(invoice=_unreconciled_invoice())
    extractions = [original]
    state = _initial_state(extractions=extractions, selected=0)

    update = await nodes.validate_reconcile(state)

    assert update["extractions"] is not extractions
    assert update["extractions"][0] is not original
    assert update["extractions"][0].issues
    assert extractions == [original]
    assert original.issues == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "node", [nodes.specialist_extract, nodes.frontier_extract], ids=lambda n: n.__name__
)
async def test_failed_extractor_node_leaves_selected_out_of_its_update(node):
    # only a parsed invoice may be selected
    extractor = _FakeExtractor(_failed("invalid_output: boom"))

    update = await node(extractor, _initial_state(extractions=[_record()]))

    assert "selected" not in update
    assert len(update["extractions"]) == 2


# --- through run_extraction: the runner's real initial state ----------------


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("specialist_result", "frontier_result", "frontier_calls", "final_extractor"),
    [
        pytest.param(
            _extracted(_invoice()), None, 0, "specialist", id="specialist-clean"
        ),
        pytest.param(
            _extracted(_unreconciled_invoice()),
            _extracted(_invoice()),
            0,
            "specialist",
            id="specialist-has-issues",
        ),
        pytest.param(
            _failed("not valid json"),
            _extracted(_invoice()),
            1,
            "frontier",
            id="specialist-unparseable-frontier-extracts",
        ),
        pytest.param(
            _failed("not valid json"),
            _extracted(_unreconciled_invoice()),
            1,
            "frontier",
            id="specialist-unparseable-frontier-has-issues",
        ),
        pytest.param(
            _failed("not valid json"),
            _failed("frontier boom"),
            1,
            None,
            id="both-fail",
        ),
    ],
)
async def test_run_extraction_routing_and_final_extraction(
    monkeypatch,
    persisted,
    specialist_result,
    frontier_result,
    frontier_calls,
    final_extractor,
):
    graph, _, frontier = _build(specialist_result, frontier_result)
    monkeypatch.setattr(runner, "graph", graph.with_config(_LOOP_GUARD))

    result = await runner.run_extraction(job_id=1, img=b"image-bytes", trace_id=None)

    assert len(frontier.calls) == frontier_calls
    final = _final(_rows(persisted))
    if final_extractor is None:
        assert result.status == "extraction_failed"
        assert result.error == "not valid json; frontier boom"
        assert final == []
    else:
        assert result.status == "complete"
        assert [r.extractor for r in final] == [final_extractor]


# --- what the real extractors' error handling does to a document ------------

_REQ = httpx.Request("POST", "http://api.test/v1")


def _status_error(sdk, cls_name: str, code: int):
    cls = getattr(sdk, cls_name)
    return cls(cls_name, response=httpx.Response(code, request=_REQ), body=None)


def _real_specialist_raising(monkeypatch, exc) -> SpecialistExtractor:
    monkeypatch.setattr(extractors, "encode_image_b64", lambda d: ("b64", "image/png"))
    specialist = SpecialistExtractor("http://vllm.test/v1", "key", "m", timeout=5)
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=exc)
    specialist._client = client
    return specialist


def _real_frontier_raising(monkeypatch, exc) -> FrontierExtractor:
    monkeypatch.setattr(extractors, "encode_image_b64", lambda d: ("b64", "image/png"))
    frontier = FrontierExtractor("test-model", timeout=5)
    structured = MagicMock()
    structured.ainvoke = AsyncMock(side_effect=exc)
    client = MagicMock()
    client.with_structured_output.return_value = structured
    frontier._client = client
    return frontier


@pytest.mark.anyio
async def test_specialist_rejected_request_falls_back_to_the_frontier(
    monkeypatch, persisted
):
    specialist = _real_specialist_raising(
        monkeypatch, _status_error(openai, "BadRequestError", 400)
    )
    frontier = _FakeExtractor(_extracted(_invoice()))
    graph = build_graph(specialist=specialist, frontier=frontier)

    await graph.ainvoke(_initial_state(), config=_LOOP_GUARD)

    assert len(frontier.calls) == 1
    rows = _rows(persisted)
    assert rows[0].parse_error.startswith("rejected_input")
    # no reply came back, so there is no raw output to keep
    assert rows[0].raw_output is None
    assert rows[0].model == "m"
    assert _final(rows)[0].extractor == "frontier"


@pytest.mark.anyio
async def test_wrong_specialist_key_fails_the_run_without_paying_for_the_frontier(
    monkeypatch, persisted
):
    specialist = _real_specialist_raising(
        monkeypatch, _status_error(openai, "AuthenticationError", 401)
    )
    frontier = _FakeExtractor(_extracted(_invoice()))
    graph = build_graph(specialist=specialist, frontier=frontier)

    with pytest.raises(openai.AuthenticationError):
        await graph.ainvoke(_initial_state(), config=_LOOP_GUARD)

    assert frontier.calls == []
    assert persisted == []


@pytest.mark.anyio
async def test_wrong_frontier_key_during_the_fallback_fails_the_run(
    monkeypatch, persisted
):
    # nothing is written: the job errors and the whole run is retried
    specialist = _FakeExtractor(_failed("invalid_output: not valid json"))
    frontier = _real_frontier_raising(
        monkeypatch, _status_error(anthropic, "AuthenticationError", 401)
    )
    graph = build_graph(specialist=specialist, frontier=frontier)

    with pytest.raises(anthropic.AuthenticationError):
        await graph.ainvoke(_initial_state(), config=_LOOP_GUARD)

    assert persisted == []
