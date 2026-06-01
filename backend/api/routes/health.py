"""Health-check route; used by load balancers and monitoring to verify the API is alive."""

from fastapi import APIRouter

router = APIRouter()


@router.get("/")
def health():
    """Return a simple status payload confirming the service is running."""
    return {"status": "ok"}
