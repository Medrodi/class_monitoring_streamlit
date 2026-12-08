"""Вспомогательные функции: файловая система, чтение изображений."""

import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .config import SESSIONS_DIR


import shutil

def new_session_dir(base: Path | None = None, ) -> Path:
    """Создаёт папку новой сессии и удаляет старые, оставляя только keep_last последних."""
    base = Path(base or SESSIONS_DIR)
    base.mkdir(parents=True, exist_ok=True)

    # Удаляем старые папки сессий, чтобы не забивать диск сервера
    existing = sorted([p for p in base.iterdir() if p.is_dir()])
    for old_dir in existing[:-1]:
        shutil.rmtree(old_dir, ignore_errors=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = base / stamp
    suffix = 1
    while path.exists():
        path = base / f"{stamp}_{suffix:02d}"
        suffix += 1
    for sub in ("source", "segments", "faces"):
        (path / sub).mkdir(parents=True, exist_ok=True)
    return path



def safe_filename(name: str) -> str:
    """Имя файла без каталогов и недопустимых символов."""
    name = Path(str(name)).name
    cleaned = re.sub(r"[^\w.\- ]+", "_", name, flags=re.UNICODE).strip()
    return cleaned or "file"


def decode_image(data: bytes):
    """Байты изображения -> BGR-массив (или None)."""
    if not data:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def imread_unicode(path) -> np.ndarray | None:
    """cv2.imread, работающий с путями, содержащими не-ASCII символы."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, image) -> bool:
    """cv2.imwrite, работающий с путями, содержащими не-ASCII символы."""
    path = Path(path)
    ext = path.suffix or ".jpg"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def fmt_hm(value: datetime) -> str:
    return value.strftime("%H:%M")


def fmt_hms(value: datetime) -> str:
    return value.strftime("%H:%M:%S")


def relative_to(path, root) -> str:
    """Путь относительно корня сессии в стиле posix (для отчётов)."""
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()
