import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .routes import analysis, upload

app = FastAPI(title="From Pixels to Gaze API", version="0.1.0")


@app.middleware("http")
async def limit_body(request: Request, call_next):
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > config.MAX_UPLOAD_BYTES + 64 * 1024:
        return JSONResponse({"detail": "File exceeds the 10 MB limit."}, status_code=413)
    return await call_next(request)


# Same-origin hosting is the production default. Additional origins can be
# supplied through CORS_ALLOWED_ORIGINS as a comma-separated environment value.
origins = [item.strip() for item in os.getenv("CORS_ALLOWED_ORIGINS", "").split(",") if item.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_origin_regex=r"^http://(localhost|127[.]0[.]0[.]1)(:[0-9]+)?$",
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(upload.router)
app.include_router(analysis.router)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api")
def info():
    return {"name": app.title, "version": app.version, "docs": "/docs",
            "research_model_connected": True}


# Serve the static website from the same App Service as the API.
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"


@app.get("/", include_in_schema=False)
def frontend_index():
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
