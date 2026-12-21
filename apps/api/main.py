"""Local-only FastAPI endpoints for dataset upload and analysis."""

import json
import logging
import re
import shutil
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Callable

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.requests import Request

from core.ingest import load_table, profile
from core.service import AnalysisResult, analyze

logger = logging.getLogger("auditlens.api")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_QUESTION_LENGTH = 500
UPLOAD_TTL = timedelta(hours=24)
DATASET_ID_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)
ALLOWED_SUFFIXES = {".csv", ".xlsx"}


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)


def _remove_expired_uploads(upload_root: Path) -> None:
    cutoff = datetime.now(timezone.utc).timestamp() - UPLOAD_TTL.total_seconds()
    upload_root.mkdir(parents=True, exist_ok=True)
    for child in upload_root.iterdir():
        if child.is_symlink() or not child.is_dir():
            continue
        dataset_files = [
            path for path in (child / "dataset.csv", child / "dataset.xlsx")
            if path.is_file()
        ]
        uploaded_at = min(
            (path.stat().st_mtime for path in dataset_files),
            default=child.stat().st_mtime,
        )
        if uploaded_at < cutoff:
            shutil.rmtree(child)


def _masked_profile(dataset_path: Path) -> dict[str, object]:
    dataset = load_table(dataset_path)
    summary = profile(dataset, cleaning_enabled=False).model_dump(mode="json")
    pii_columns = set(summary["pii_columns"])
    for column in summary["columns"]:
        if column["name"] in pii_columns:
            column["samples"] = []
            column["min_value"] = None
            column["max_value"] = None
    return summary


def _dataset_directory(upload_root: Path, dataset_id: str) -> Path:
    if not DATASET_ID_PATTERN.fullmatch(dataset_id):
        raise HTTPException(status_code=404, detail="DATASET_NOT_FOUND")
    directory = upload_root / dataset_id
    if not directory.is_dir() or directory.is_symlink():
        raise HTTPException(status_code=404, detail="DATASET_NOT_FOUND")
    return directory


def _read_history(history_path: Path) -> list[dict[str, object]]:
    if not history_path.exists():
        return []
    payload = json.loads(history_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Dataset history is invalid.")
    return payload


def _write_history(history_path: Path, history: list[dict[str, object]]) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=history_path.parent,
        suffix=".tmp",
        delete=False,
    ) as temporary:
        json.dump(history, temporary, ensure_ascii=False)
        temporary.flush()
        temporary_path = Path(temporary.name)
    temporary_path.replace(history_path)


def create_app(
    upload_root: Path = Path("data/uploads"),
    analysis_function: Callable[..., AnalysisResult] = analyze,
) -> FastAPI:
    resolved_upload_root = Path(upload_root).resolve()
    request_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        _remove_expired_uploads(resolved_upload_root)
        yield

    app = FastAPI(title="AuditLens API", lifespan=lifespan)
    app.state.request_lock = request_lock

    @app.exception_handler(RequestValidationError)
    async def invalid_request_handler(_: Request, __: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"code": "INVALID_REQUEST"})

    @app.exception_handler(Exception)
    async def unexpected_error_handler(_: Request, error: Exception) -> JSONResponse:
        logger.error("request_failed error_type=%s", type(error).__name__)
        return JSONResponse(status_code=500, content={"code": "INTERNAL_ERROR"})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/datasets")
    def upload_dataset(file: Annotated[UploadFile, File()]) -> dict[str, object]:
        filename = file.filename or ""
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(status_code=415, detail="UNSUPPORTED_FILE_TYPE")

        dataset_id = str(uuid.uuid4())
        dataset_directory = resolved_upload_root / dataset_id
        dataset_directory.mkdir(parents=True, exist_ok=False)
        destination = dataset_directory / f"dataset{suffix}"
        bytes_written = 0
        try:
            with request_lock:
                try:
                    with destination.open("wb") as saved_file:
                        while True:
                            chunk = file.file.read(64 * 1024)
                            if not chunk:
                                break
                            bytes_written += len(chunk)
                            if bytes_written > MAX_UPLOAD_BYTES:
                                raise HTTPException(status_code=413, detail="UPLOAD_TOO_LARGE")
                            saved_file.write(chunk)
                    profile_summary = _masked_profile(destination)
                except HTTPException:
                    shutil.rmtree(dataset_directory, ignore_errors=True)
                    raise
                except Exception as error:
                    logger.error("upload_profile_failed error_type=%s", type(error).__name__)
                    shutil.rmtree(dataset_directory, ignore_errors=True)
                    raise HTTPException(status_code=422, detail="INVALID_DATASET") from error
        finally:
            file.file.close()

        return {"dataset_id": dataset_id, "profile": profile_summary}

    @app.post("/datasets/{dataset_id}/ask")
    def ask_dataset(dataset_id: str, request: AskRequest) -> dict[str, object]:
        dataset_directory = _dataset_directory(resolved_upload_root, dataset_id)
        dataset_paths = [
            path for path in dataset_directory.iterdir()
            if path.name in {"dataset.csv", "dataset.xlsx"} and path.is_file()
        ]
        if len(dataset_paths) != 1:
            raise HTTPException(status_code=404, detail="DATASET_NOT_FOUND")
        with request_lock:
            try:
                result = analysis_function(dataset_paths[0], request.question)
            except Exception as error:
                logger.error("analysis_failed error_type=%s", type(error).__name__)
                raise HTTPException(status_code=503, detail="ANALYSIS_UNAVAILABLE") from error
            history_path = dataset_directory / "history.json"
            try:
                history = _read_history(history_path)
                history.append({
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "question": request.question,
                    "result": result.model_dump(mode="json"),
                })
                _write_history(history_path, history)
            except Exception as error:
                logger.error("history_write_failed error_type=%s", type(error).__name__)
                raise HTTPException(status_code=500, detail="HISTORY_UNAVAILABLE") from error
        return result.model_dump(mode="json")

    @app.get("/datasets/{dataset_id}/history")
    def dataset_history(dataset_id: str) -> list[dict[str, object]]:
        dataset_directory = _dataset_directory(resolved_upload_root, dataset_id)
        with request_lock:
            try:
                return _read_history(dataset_directory / "history.json")
            except Exception as error:
                logger.error("history_read_failed error_type=%s", type(error).__name__)
                raise HTTPException(status_code=500, detail="HISTORY_UNAVAILABLE") from error

    return app


app = create_app()
