"""Root ASGI module so `uvicorn main:app --reload` works directly."""

from app.main import app

__all__ = ["app"]
