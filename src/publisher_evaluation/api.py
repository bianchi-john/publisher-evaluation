"""HTTP API and the static web interface."""
from __future__ import annotations

import csv
import io
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .errors import AppError
from .models import FAMILY_LABELS, MAX_CUSTOM_BYTES, import_zip
from .service import Service

STATIC = Path(__file__).parent / "static"
MAX_PAGE = 1000


class EvaluateIn(BaseModel):
    url: str | None = Field(None, max_length=4096)
    title: str | None = Field(None, max_length=1000)
    text: str | None = Field(None, max_length=200_000)
    domain: str | None = Field(None, max_length=253)
    keep_text: bool = False
    models: list[str] | None = Field(None, max_length=100)   # family keys / custom ids; None = every model


def gliner_ready():
    try:
        from huggingface_hub import try_to_load_from_cache
        from .anonymize import GLINER_MODEL
        return isinstance(try_to_load_from_cache(GLINER_MODEL, "gliner_config.json"), str)
    except Exception:
        return False


def create_app(service: Service) -> FastAPI:
    app = FastAPI(title="Publisher Evaluation", version=__version__, docs_url="/api/docs", redoc_url=None)

    @app.exception_handler(AppError)
    async def app_error(_: Request, e: AppError):
        return JSONResponse(e.as_dict(), status_code=e.status)

    @app.get("/api/status")
    def status():
        return {"version": __version__, "device": service.device, "public": service.public, "offline": service.offline,
                "gliner_ready": gliner_ready(),
                "families": [{"key": k, "label": v} for k, v in FAMILY_LABELS.items()],
                "paper_outlets": len(service.store.split), "paper_articles": len(service.store.released())}

    @app.get("/api/models")
    def models():
        return [m.public() for m in service.models]

    @app.post("/api/models/scan")
    def scan():
        service.require_local()
        return [m.public() for m in service.scan()]

    @app.post("/api/models/import")
    def import_model(file: UploadFile = File(...)):
        # a plain `def`: FastAPI runs it in a worker thread, so the probe run (up to minutes) never blocks the server
        service.require_local()
        with tempfile.NamedTemporaryFile(suffix=".zip") as tmp:
            size = 0
            while block := file.file.read(1 << 20):
                size += len(block)
                if size > MAX_CUSTOM_BYTES:
                    raise AppError("PAYLOAD_TOO_LARGE", "The ZIP is larger than 2 GB.")
                tmp.write(block)
            tmp.flush()
            try:
                name = import_zip(tmp.name, service.models_dir)
            except (OSError, ValueError, KeyError) as e:
                raise AppError("MODEL_INVALID", f"The ZIP could not be read: {e}")
        service.scan()
        model = next(m for m in service.models if m.model_id == f"custom/{name}")
        return model.public()

    @app.get("/api/plan")
    def plan(domain: str):
        return [{k: v for k, v in e.items() if k != "use"} | {"models": [m.model_id for m in e["use"]]}
                for e in service.plan(domain)]

    @app.post("/api/evaluate")
    def evaluate(body: EvaluateIn):
        if not body.url and not body.text:
            raise AppError("INVALID_INPUT", "Give a URL or a text.")
        return service.submit(url=body.url, title=body.title, text=body.text, domain=body.domain,
                              keep_text=body.keep_text, models=body.models)

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        if job_id not in service.jobs:
            raise AppError("NOT_FOUND", "No such job.")
        return service.jobs[job_id]

    @app.get("/api/publishers")
    def publishers(model: str | None = None):
        return service.publishers(model)

    @app.get("/api/articles")
    def articles(domain: str | None = None, q: str = "", origin: str = "", sort: str = "domain", desc: bool = False,
                 offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=MAX_PAGE)):
        return service.articles(domain, q, origin, sort, desc, offset, limit)

    @app.get("/api/articles/{article_id:path}")
    def article(article_id: str):
        return service.article_detail(article_id)

    @app.get("/api/export/articles.csv")
    def export(domain: str | None = None):
        page = service.articles(domain)
        rows, keys = page["rows"], page["models"]
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["article_id", "origin", "url", "domain"] + [f"score_{k}" for k in keys])
        for r in rows:
            w.writerow([r["article_id"], r.get("origin", ""), r.get("url", ""), r.get("domain", "")]
                       + [r["scores"].get(k, "") for k in keys])
        return Response(buf.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": "attachment; filename=articles.csv"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    return app
