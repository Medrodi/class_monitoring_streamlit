"""Константы и настройки системы мониторинга дисциплины."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "best.onnx"
FACE_DET_MODEL_PATH = ROOT / "models" / "det_10g.onnx"
FACE_REC_MODEL_PATH = ROOT / "models" / "w600k_r50_fp16.onnx"
FACE_DB_PATH = ROOT / "face_db.pkl"
STUDENTS_DIR = ROOT / "students_photos"
STUDENT_FACES_DIR = ROOT / "student_faces"
SESSIONS_DIR = ROOT / "sessions"

UNKNOWN = "Неизвестный"

# Ключи совпадают с именами классов модели best.pt
VIOLATIONS = {
    "closed_eyes": {
        "label": "Сон на занятии",
        "hold": 2.0,
        "color": (0, 140, 255),
    },
    "cell phone": {
        "label": "Использование телефона",
        "hold": 1.5,
        "color": (60, 60, 230),
    },
    "bottle": {
        "label": "Запрещённые предметы",
        "hold": 2.0,
        "color": (0, 200, 90),
    },
}

DEFAULT_CONF = 0.4
DEFAULT_MIN_DURATION = 2.0
DEFAULT_BUFFER_AFTER = 3.0
DEFAULT_FRAME_SKIP = 2
DEFAULT_FACE_TH = 0.45

CONFIRM_HITS = 2
MISS_LIMIT = 3
FACE_PAD = 1.6
MAX_SAMPLES = 8
IMAGE_TYPES = ("jpg", "jpeg", "png", "bmp", "webp")
