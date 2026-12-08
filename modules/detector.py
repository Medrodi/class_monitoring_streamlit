"""Детекция нарушений моделью YOLO в формате ONNX (через onnxruntime)."""

import ast
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .config import VIOLATIONS


@dataclass
class Detection:
    cls_name: str
    violation: str
    box: tuple[int, int, int, int]
    conf: float


class YoloDetector:
    """Обёртка над onnxruntime.InferenceSession для модели YOLO (end2end=True)."""

    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Не найдена модель: {self.model_path}")

        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.imgsz = 640

        # Извлекаем словарь классов из метаданных ONNX-модели
        meta = self.session.get_modelmeta().custom_metadata_map
        raw_names = meta.get("names", "{}")
        parsed_names = ast.literal_eval(raw_names)
        self.names: dict[int, str] = {int(k): str(v) for k, v in parsed_names.items()}

        self.classes = [cls for cls in VIOLATIONS if cls in set(self.names.values())]

    def _letterbox(self, frame: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        """Приводит кадр к квадрату 640x640 с серыми полями (114, 114, 114)."""
        h, w = frame.shape[:2]
        scale = min(self.imgsz / w, self.imgsz / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))

        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)

        pad_x = (self.imgsz - nw) // 2
        pad_y = (self.imgsz - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

        # BGR -> RGB, HWC -> CHW, нормализация [0, 1] и добавление batch-размерности
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        return blob, scale, pad_x, pad_y

    def predict(self, frame: np.ndarray, conf_th: float) -> list[Detection]:
        if not self.classes:
            return []

        h, w = frame.shape[:2]
        blob, scale, pad_x, pad_y = self._letterbox(frame)

        # Выход модели с end2end=True имеет форму (1, N, 6): [x1, y1, x2, y2, conf, cls_id]
        outputs = self.session.run(None, {self.input_name: blob})[0]
        preds = outputs[0] if outputs.ndim == 3 else outputs

        found: list[Detection] = []
        for row in preds:
            x1, y1, x2, y2, conf, cls_id = row[:6]
            if float(conf) < conf_th:
                continue

            cls_name = self.names.get(int(cls_id))
            if cls_name not in VIOLATIONS:
                continue

            # Пересчитываем координаты из 640x640 с отступами обратно в размер исходного кадра
            orig_x1 = int(np.clip(round((x1 - pad_x) / scale), 0, w))
            orig_y1 = int(np.clip(round((y1 - pad_y) / scale), 0, h))
            orig_x2 = int(np.clip(round((x2 - pad_x) / scale), 0, w))
            orig_y2 = int(np.clip(round((y2 - pad_y) / scale), 0, h))

            found.append(
                Detection(
                    cls_name=cls_name,
                    violation=VIOLATIONS[cls_name]["label"],
                    box=(orig_x1, orig_y1, orig_x2, orig_y2),
                    conf=float(conf),
                )
            )

        return found
