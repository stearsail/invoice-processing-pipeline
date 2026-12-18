from dataclasses import dataclass
from typing import Literal
from invoice_pipeline.workflow import graph
from langfuse.langchain import CallbackHandler


@dataclass
class ExtractionResult:
    status: Literal["complete", "extraction_failed"]
    error: str | None = None
    final_extractor: Literal["specialist", "frontier"] | None = None
    issue_count: int | None = None


async def run_extraction(
    job_id: int, img: bytes, trace_id: str | None
) -> ExtractionResult:
    handler = CallbackHandler()
    final_state = await graph.ainvoke(
        config={"callbacks": [handler]},
        input={
            "job_id": job_id,
            "image": img,
            "extractions": [],
            "selected": None,
            "trace_id": trace_id,
        },
    )
    if final_state["selected"] is None:
        # nothing parsed, so every record carries its own parse_error
        return ExtractionResult(
            status="extraction_failed",
            error="; ".join(r.parse_error for r in final_state["extractions"]),
        )
    selected = final_state["extractions"][final_state["selected"]]
    return ExtractionResult(
        status="complete",
        final_extractor=selected.extractor,
        issue_count=len(selected.issues),
    )
