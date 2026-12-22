"""DermaScan API: checks one skin photo and, when enabled, runs the research model.

Symptom guidance never reaches this service; the browser works it out locally.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from src.dermascan.imaging import MAX_BYTES, prepare_image
from src.dermascan.inference import ModelService
from src.dermascan.labels import needs_review
from src.dermascan.schemas import ModelInfo, PhotoResult

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
logger = logging.getLogger("dermascan.api")
VERSION = "4.0.0"


def create_app(service: ModelService | None = None) -> FastAPI:
    model_service = service or ModelService(
        Path(os.getenv("MODEL_DIR", str(ROOT / "models"))),
        os.getenv("ENABLE_LEGACY_MODEL", "false").lower() == "true",
    )
    requests_by_client: OrderedDict[str, deque] = OrderedDict()
    max_requests = int(os.getenv("ANALYSIS_RATE_LIMIT", "12"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await run_in_threadpool(model_service.load)
        app.state.analysis_slots = asyncio.Semaphore(2)
        yield

    app = FastAPI(
        title="DermaScan",
        version=VERSION,
        lifespan=lifespan,
        description="Skin photo checks and research classification. Not a diagnostic medical device.",
    )
    app.state.model_service = model_service
    app.add_middleware(
        CORSMiddleware,
        allow_origins=os.getenv(
            "CORS_ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(","),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        allow_credentials=False,
    )

    @app.middleware("http")
    async def security(request: Request, call_next):
        request_id = uuid4().hex
        if request.url.path in {"/api/v1/photo"}:
            # Do not trust client-provided forwarding headers.
            client = request.client.host if request.client else "unknown"
            now = time.monotonic()
            bucket = requests_by_client.setdefault(client, deque())
            requests_by_client.move_to_end(client)
            while bucket and bucket[0] < now - 60:
                bucket.popleft()
            if len(bucket) >= max_requests:
                return JSONResponse(
                    {"detail": "Terlalu banyak foto dikirim. Coba lagi dalam satu menit."},
                    status_code=429,
                    headers={"Retry-After": "60", "Cache-Control": "no-store"},
                )
            bucket.append(now)
            while len(requests_by_client) > 2048:
                requests_by_client.popitem(last=False)
            try:
                if int(request.headers.get("content-length", "0")) > MAX_BYTES + 64 * 1024:
                    return JSONResponse({"detail": "Foto maksimal 10 MB."}, status_code=413)
            except ValueError:
                return JSONResponse({"detail": "Ukuran permintaan tidak valid."}, status_code=400)
        response = await call_next(request)
        response.headers.update(
            {
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Cache-Control": "no-store",
                "X-Request-ID": request_id,
            }
        )
        return response

    @app.get("/health")
    def health():
        return {"status": "ok", "version": VERSION, "model": model_service.describe()}

    @app.get("/ready")
    def ready():
        if os.getenv("REQUIRE_MODEL", "false").lower() == "true" and model_service.model is None:
            return JSONResponse({"status": "model_unavailable"}, status_code=503)
        return {"status": "ready", "mode": model_service.kind}

    @app.get("/api/v1/knowledge")
    def knowledge():
        return json.loads((ROOT / "content" / "education.json").read_text(encoding="utf-8"))

    @app.get("/api/v1/model", response_model=ModelInfo)
    def model_info():
        return model_service.describe()

    @app.post("/api/v1/photo", response_model=PhotoResult)
    async def photo(
        request: Request,
        consent: Annotated[bool, Form()],
        file: Annotated[UploadFile, File()],
        image_kind: Annotated[Literal["clinical", "dermoscopy"], Form()] = "clinical",
    ):
        if not consent:
            raise HTTPException(422, "Persetujuan pemrosesan foto diperlukan.")
        started = time.perf_counter()
        try:
            contents = await file.read(MAX_BYTES + 1)
        finally:
            await file.close()
        if len(contents) > MAX_BYTES:
            raise HTTPException(413, "Foto maksimal 10 MB.")
        try:
            image = await run_in_threadpool(prepare_image, contents)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

        status, reason = "retake" if image.issues else "checked", None
        candidates: list[dict] = []
        attention = None
        if not image.issues and model_service.model is None:
            reason = "model_off"
        elif not image.issues:

            async def infer():
                async with request.app.state.analysis_slots:
                    found = await run_in_threadpool(model_service.predict, image, image_kind)
                    grid = None
                    if found:
                        try:
                            grid = await run_in_threadpool(
                                model_service.attention, image, found[0]["code"]
                            )
                        except Exception:
                            logger.exception("Attention map failed")
                    return found, grid

            try:
                candidates, attention = await asyncio.wait_for(infer(), 30)
                status, reason = ("matched", None) if candidates else ("checked", "out_of_scope")
            except asyncio.TimeoutError as exc:
                raise HTTPException(503, "Layanan foto sedang penuh. Coba lagi sebentar.") from exc
            except Exception:
                logger.exception("Research inference failed")
                reason = "model_failed"
        return {
            "id": uuid4().hex,
            "status": status,
            "reason": reason,
            "quality": {"width": image.width, "height": image.height, "issues": image.issues},
            "candidates": candidates,
            "needs_review": needs_review(candidates),
            "attention": attention,
            "model": model_service.describe(),
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
        }

    return app


app = create_app()
