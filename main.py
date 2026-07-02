"""
main.py – Application entrypoint.

Run with:
    uv run uvicorn main:app --reload --host 0.0.0.0 --port 8000

Or directly:
    uv run python main.py
"""

import uvicorn

from app.application import create_app
from app.core.config import settings

# Build the ASGI application
app = create_app()

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
        log_level="info",
    )
