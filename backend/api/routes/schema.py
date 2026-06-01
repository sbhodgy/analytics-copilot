"""Schema route: exposes the full semantic layer (metrics, glossary, joins, examples)."""

from fastapi import APIRouter
from backend.semantic.loader import load_all_semantics

router = APIRouter()


@router.get("/")
def schema():
    """Return all semantic layer definitions as a JSON object."""
    return load_all_semantics()
