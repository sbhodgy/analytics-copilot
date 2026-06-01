"""Sessions router: list, load, and delete conversation sessions."""

from fastapi import APIRouter, HTTPException, Response

from backend.memory.query_history import (
    delete_all_sessions,
    delete_session,
    get_all_sessions,
    get_full_session,
)

router = APIRouter()


@router.get("/")
def list_sessions() -> list[dict]:
    """Return metadata for all sessions, newest first."""
    return get_all_sessions()


@router.get("/{session_id}")
def get_session(session_id: str) -> dict:
    """Return all turns for a session in chronological order."""
    turns = get_full_session(session_id)
    if not turns:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "turns": turns}


@router.delete("/", status_code=204)
def delete_all_conversations() -> Response:
    """Delete every session and all their turns, then return 204 No Content."""
    delete_all_sessions()
    return Response(status_code=204)


@router.delete("/{session_id}", status_code=204)
def delete_conversation(session_id: str) -> Response:
    """Delete all history for a session and return 204 No Content."""
    delete_session(session_id)
    return Response(status_code=204)
