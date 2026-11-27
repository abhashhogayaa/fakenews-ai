from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import config
from .routes import router
from .utils import ModelNotAvailable

app = FastAPI(title="Explainable Multimodal Fake News & Deepfake Detection", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])
app.include_router(router)


@app.exception_handler(ModelNotAvailable)
async def model_missing(_: Request, exc: ModelNotAvailable):
    return JSONResponse(status_code=503, content={"detail": str(exc)})
