"""FastAPI application entry point; registers all routers and configures the app."""

import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api.routes.chat import router as chat_router
from backend.api.routes.data import router as data_router
from backend.api.routes.health import router as health_router
from backend.api.routes.schema import router as schema_router
from backend.api.routes.sessions import router as sessions_router
from backend.core.config import CORS_ORIGINS

logger = logging.getLogger(__name__)

app = FastAPI(title="Semantic Analytics Copilot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception(
        "Unhandled %s on %s %s", type(exc).__name__, request.method, request.url.path
    )
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


app.include_router(chat_router, prefix="/chat")
app.include_router(data_router, prefix="/data")
app.include_router(health_router, prefix="/health")
app.include_router(schema_router, prefix="/schema")
app.include_router(sessions_router, prefix="/sessions")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
