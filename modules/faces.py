"""Распознавание лиц: движок SCRFD + ArcFace на ONNX и база студентов."""

import pickle
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .config import (FACE_DB_PATH, FACE_DET_MODEL_PATH, FACE_REC_MODEL_PATH,
                     IMAGE_TYPES, STUDENT_FACES_DIR, STUDENTS_DIR, UNKNOWN)
from .utils import imread_unicode, imwrite_unicode

ARCFACE_POINTS = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)


def _normalize(vec: np.ndarray) -> np.ndarray:
    return vec / (np.linalg.norm(vec) + 1e-8)


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Поворот, масштаб и сдвиг, переводящие точки src в dst (метод Умеямы)."""
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    cov = dst_c.T @ src_c / len(src)
    u, s, vt = np.linalg.svd(cov)
    d = np.array([1.0, -1.0 if np.linalg.det(cov) < 0 else 1.0])
    rotation = u @ np.diag(d) @ vt
    scale = (s * d).sum() / src_c.var(0).sum()
    shift = dst_mean - scale * rotation @ src_mean
    return np.hstack([scale * rotation, shift[:, None]])


@dataclass
class DetectedFace:
    bbox: np.ndarray
    kps: np.ndarray
    det_score: float
    embedding: np.ndarray


class _SafeUnpickler(pickle.Unpickler):
    """Разрешает при чтении базы только массивы NumPy."""

    _ALLOWED = {
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
    }

    def find_class(self, module, name):
        if (module, name) in self._ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Недопустимый объект в файле базы: {module}.{name}")


class FaceEngine:
    """Модели InsightFace (buffalo_l) без пакета insightface."""

    def __init__(
        self,
        det_size: tuple[int, int] = (640, 640),
        detector_path: str | Path = FACE_DET_MODEL_PATH,
        recognizer_path: str | Path = FACE_REC_MODEL_PATH,
    ):
        self.det_size = det_size[0]
        self.detector = ort.InferenceSession(str(detector_path), providers=["CPUExecutionProvider"])
        self.recognizer = ort.InferenceSession(str(recognizer_path), providers=["CPUExecutionProvider"])

    def _find_raw(self, image: np.ndarray, threshold: float = 0.5):
        size = self.det_size
        h, w = image.shape[:2]
        scale = size / max(h, w)
        canvas = np.zeros((size, size, 3), np.uint8)
        canvas[:int(h * scale), :int(w * scale)] = cv2.resize(image, (int(w * scale), int(h * scale)))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128, (size, size), (127.5, 127.5, 127.5), swapRB=True)
        out = self.detector.run(None, {self.detector.get_inputs()[0].name: blob})

        boxes, points, scores = [], [], []
        for i, stride in enumerate([8, 16, 32]):
            score = out[i].ravel()
            side = size // stride
            centers = np.stack(np.mgrid[:side, :side][::-1], axis=-1).reshape(-1, 2) * stride
            centers = np.repeat(centers, 2, axis=0).astype(np.float32)
            keep = score >= threshold
            if not np.any(keep):
                continue
            c, d, k = centers[keep], out[i + 3][keep] * stride, out[i + 6][keep] * stride
            boxes.append(np.stack([c[:, 0] - d[:, 0], c[:, 1] - d[:, 1], c[:, 0] + d[:, 2], c[:, 1] + d[:, 3]], 1))
            points.append(c[:, None, :] + k.reshape(-1, 5, 2))
            scores.append(score[keep])

        if not boxes:
            return []

        boxes, points, scores = np.concatenate(boxes) / scale, np.concatenate(points) / scale, np.concatenate(scores)
        keep = cv2.dnn.NMSBoxes([[a, b, c - a, d - b] for a, b, c, d in boxes.tolist()], scores.tolist(), threshold, 0.4)
        if len(keep) == 0:
            return []
        return [(boxes[j], points[j], float(scores[j])) for j in np.array(keep).ravel()]

    def _get_embedding(self, image: np.ndarray, face_raw) -> np.ndarray:
        aligned = cv2.warpAffine(image, similarity_transform(face_raw[1], ARCFACE_POINTS), (112, 112), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(aligned, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        emb = self.recognizer.run(None, {self.recognizer.get_inputs()[0].name: blob})[0][0]
        return _normalize(emb.astype(np.float32))

    def find(self, frame: np.ndarray) -> list[DetectedFace]:
        raw_faces = self._find_raw(frame)
        return [
            DetectedFace(bbox=f[0], kps=f[1], det_score=f[2], embedding=self._get_embedding(frame, f))
            for f in raw_faces
        ]

    def embedding(self, frame: np.ndarray) -> np.ndarray | None:
        faces = self.find(frame)
        if not faces:
            return None
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return face.embedding


class FaceDB:
    """База эмбеддингов студентов: имя -> нормированный вектор."""

    def __init__(self, path: str | Path = FACE_DB_PATH,
                 face_engine: FaceEngine | None = None):
        self.path = Path(path)
        self.face_engine = face_engine
        self._data: dict[str, np.ndarray] = {}
        self._photos: dict[str, str] = {}
        self.load_error: str | None = None
        self._load()

    def _load(self):
        if not self.path.exists():
            return
        try:
            with open(self.path, "rb") as fh:
                raw = _SafeUnpickler(fh).load()
            if not isinstance(raw, dict):
                raise ValueError("ожидался словарь имя -> эмбеддинг")
            self._data = {str(k): _normalize(np.asarray(v, dtype=np.float32))
                          for k, v in raw.items()}
        except Exception as exc:  # noqa: BLE001
            self.load_error = str(exc)

    def save(self):
        with open(self.path, "wb") as fh:
            pickle.dump(self._data, fh)

    def names(self) -> list[str]:
        return sorted(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def remove(self, name: str):
        self._data.pop(name, None)
        self._photos.pop(name, None)
        self.save()

    def photo(self, name: str) -> str | None:
        cached = self._photos.get(name)
        if cached and Path(cached).exists():
            return cached

        preview = STUDENT_FACES_DIR / f"{name}.jpg"
        if preview.exists():
            return str(preview)

        folder = STUDENTS_DIR / name.replace(" ", "_")
        if folder.exists():
            for file in sorted(folder.iterdir()):
                if file.suffix.lower().lstrip(".") in IMAGE_TYPES:
                    return str(file)
        return None

    def match(self, embedding: np.ndarray, threshold: float) -> tuple[str, float]:
        if not self._data or embedding is None:
            return UNKNOWN, 0.0
        emb = _normalize(np.asarray(embedding, dtype=np.float32))
        best_name, best_score = UNKNOWN, -1.0
        for name, ref in self._data.items():
            score = float(np.dot(emb, ref))
            if score > best_score:
                best_name, best_score = name, score
        if best_score < threshold:
            return UNKNOWN, max(best_score, 0.0)
        return best_name, best_score

    def register(self, name: str, images: list[np.ndarray],
                 engine: FaceEngine | None = None) -> tuple[int, list[str]]:
        engine = engine or self.face_engine
        if engine is None:
            raise RuntimeError("Не задан FaceEngine")

        vectors, errors = [], []
        for idx, image in enumerate(images, 1):
            faces = engine.find(image)
            if len(faces) != 1:
                errors.append(f"Фото {idx}: найдено лиц — {len(faces)}, пропущено.")
                continue
            vectors.append(_normalize(faces[0].embedding))

        if not vectors:
            return 0, errors or ["Ни на одном фото не найдено ровно одно лицо."]

        self._data[name] = _normalize(np.mean(vectors, axis=0))
        self.save()
        self._save_preview(name, images, engine)
        return len(vectors), errors

    def _save_preview(self, name: str, images: list[np.ndarray],
                      engine: FaceEngine):
        STUDENT_FACES_DIR.mkdir(parents=True, exist_ok=True)
        for image in images:
            faces = engine.find(image)
            if len(faces) != 1:
                continue
            x1, y1, x2, y2 = (int(v) for v in faces[0].bbox)
            h, w = image.shape[:2]
            pad_x, pad_y = int((x2 - x1) * 0.25), int((y2 - y1) * 0.25)
            crop = image[max(0, y1 - pad_y):min(h, y2 + pad_y),
                         max(0, x1 - pad_x):min(w, x2 + pad_x)]
            if crop.size == 0:
                continue
            target = STUDENT_FACES_DIR / f"{name}.jpg"
            if imwrite_unicode(target, crop):
                self._photos[name] = str(target)
            break

    def _register_preview(self, name: str, person_dir: Path,
                          engine: FaceEngine):
        images = []
        for file in sorted(Path(person_dir).iterdir()):
            if file.suffix.lower().lstrip(".") not in IMAGE_TYPES:
                continue
            image = imread_unicode(file)
            if image is not None:
                images.append(image)
            if len(images) >= 3:
                break
        self._save_preview(name, images, engine)

    def load_from_bytes(self, data: bytes) -> int:
        import io

        raw = _SafeUnpickler(io.BytesIO(data)).load()
        if not isinstance(raw, dict):
            raise ValueError("ожидался словарь имя -> эмбеддинг")
        for key, value in raw.items():
            self._data[str(key)] = _normalize(np.asarray(value, dtype=np.float32))
        self.save()
        return len(self._data)

    def rebuild_from_students(self, save: bool = True) -> int:
        """Пересборка базы по папке students_photos/<Имя>/*.jpg."""
        engine = self.face_engine
        if engine is None:
            raise RuntimeError("Не задан FaceEngine")
        if not STUDENTS_DIR.exists():
            return len(self._data)

        for person_dir in sorted(STUDENTS_DIR.iterdir()):
            if not person_dir.is_dir():
                continue
            name = person_dir.name.replace("_", " ")
            vectors = []
            for file in sorted(person_dir.iterdir()):
                if file.suffix.lower().lstrip(".") not in IMAGE_TYPES:
                    continue
                image = imread_unicode(file)
                if image is None:
                    continue
                faces = engine.find(image)
                if len(faces) == 1:
                    vectors.append(_normalize(faces[0].embedding))
            if vectors:
                self._data[name] = _normalize(np.mean(vectors, axis=0))
                self._register_preview(name, person_dir, engine)

        if save:
            self.save()
        return len(self._data)
