"""Chat route: accepts a natural-language question and returns SQL, rows and a summary."""

import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.core.orchestrator import run_pipeline, stream_pipeline

logger = logging.getLogger(__name__)
router = APIRouter()


class ChatRequest(BaseModel):
    """Request body for the POST /chat/ endpoint."""

    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str


@router.post("/")
def chat(payload: ChatRequest):
    """Run the full analytics pipeline for the question supplied in the request body."""
    try:
        return run_pipeline(payload.question, payload.session_id)
    except Exception as exc:
        logger.exception("Pipeline error for session %s", payload.session_id)
        raise HTTPException(
            status_code=500, detail="Pipeline failed. Please try again."
        ) from exc


@router.post("/stream")
def chat_stream(payload: ChatRequest):
    """Stream pipeline progress as Server-Sent Events, then emit the final result.

    Each SSE event is a JSON object:
    - ``{"type": "progress", "label": "..."}`` — emitted as each graph node completes.
    - ``{"type": "result", "payload": {...}}``  — final response, same shape as POST /.
    """
    return StreamingResponse(
        stream_pipeline(payload.question, payload.session_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
