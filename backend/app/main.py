from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import config
from .routes import analysis, upload

app = FastAPI(title="From Pixels to Gaze API", version="0.1.0")


@app.middleware("http")
async def limit_body(request: Request, call_next):
    # Early rejection by declared size; the upload route checks actual bytes.
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > config.MAX_UPLOAD_BYTES + 64 * 1024:
        return JSONResponse({"detail": "File exceeds the 10 MB limit."}, status_code=413)
    return await call_next(request)


# Added last so CORS headers also cover the 413 above.
app.add_middleware(CORSMiddleware, allow_origin_regex=config.CORS_ORIGIN_REGEX,
                   allow_methods=["GET", "POST"], allow_headers=["*"])
app.include_router(upload.router)
app.include_router(analysis.router)


@app.get("/")
def info():
    return {"name": app.title, "version": app.version, "docs": "/docs",
            "research_model_connected": True}


@app.get("/api/health")
def health():
    return {"status": "ok"}
