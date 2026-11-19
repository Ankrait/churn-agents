"""Каталог доступных датасетов и загрузка файлов для прогноза."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from backend.api.deps import require_editor
from backend.core.config import get_settings
from backend.core.constants import SUPPORTED_EXTENSIONS
from backend.db.models import User
from backend.utils.logging import get_logger

router = APIRouter(prefix="/datasets", tags=["datasets"])
logger = get_logger(__name__)

MAX_UPLOAD_BYTES = 64 * 1024 * 1024


def _display_path(path: Path, data_path: Path) -> str:
    """Путь относительно data/, либо абсолютный, если каталог вынесен наружу."""
    try:
        return path.relative_to(data_path).as_posix()
    except ValueError:
        return str(path)


def _sources() -> dict[str, Path]:
    settings = get_settings()
    return {
        "samples": settings.samples_dir,
        "uploads": settings.upload_path,
        "import": settings.import_dir,
    }


@router.get("")
async def list_datasets() -> dict[str, Any]:
    settings = get_settings()
    items: list[dict[str, Any]] = []
    for source, directory in _sources().items():
        if not directory.exists():
            continue
        for path in sorted(directory.glob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            stat = path.stat()
            items.append(
                {
                    "source": source,
                    "name": path.name,
                    "path": _display_path(path, settings.data_path),
                    "size_bytes": stat.st_size,
                    "modified_at": stat.st_mtime,
                }
            )
    return {"count": len(items), "items": items}


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    file: UploadFile = File(...),
    user: User = Depends(require_editor),
) -> dict[str, Any]:
    settings = get_settings()
    filename = Path(file.filename or "").name.strip()
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Не передано имя файла",
        )
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Неподдерживаемый формат {suffix}. Допустимо: {', '.join(SUPPORTED_EXTENSIONS)}",
        )
    target_dir = settings.upload_path
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / filename
    if target.exists():
        target = target_dir / f"{Path(filename).stem}_{int(time.time())}{suffix}"

    written = 0
    try:
        with target.open("wb") as stream:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail="Файл превышает 64 МБ",
                    )
                stream.write(chunk)
    except HTTPException:
        target.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    logger.info("dataset_uploaded name=%s size=%s user=%s", target.name, written, user.email)
    return {
        "name": target.name,
        "path": _display_path(target, settings.data_path),
        "size_bytes": written,
    }
