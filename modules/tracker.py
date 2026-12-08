"""Отслеживание нарушений, запись видеофрагментов и управление сессией."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from .config import ROOT


import cv2
import numpy as np

from .config import (CONFIRM_HITS, FACE_PAD, MAX_SAMPLES, MISS_LIMIT, UNKNOWN,
                     VIOLATIONS)
from .detector import YoloDetector
from .faces import FaceDB, FaceEngine
from .report import build_reports
from .utils import fmt_hms, imwrite_unicode, new_session_dir


@dataclass
class Settings:
    conf_th: float = 0.4
    min_duration: float = 3.0
    buffer_after: float = 5.0
    frame_skip: int = 2
    face_th: float = 0.45
    classes: tuple[str, ...] = tuple(VIOLATIONS)


@dataclass
class Incident:
    start: datetime
    end: datetime
    categories: set[str] = field(default_factory=set)
    classes: set[str] = field(default_factory=set)
    path: Path | None = None
    face_path: Path | None = None
    people: dict[str, float] = field(default_factory=dict)
    samples: list = field(default_factory=list)
    status: str = "готово"

    @property
    def duration(self) -> float:
        return max(0.0, (self.end - self.start).total_seconds())

    def type_label(self) -> str:
        return ", ".join(sorted(self.categories)) or "—"

    def violators(self) -> str:
        if self.status == "анализируется":
            return "анализируется"
        return ", ".join(n for n, _ in sorted(self.people.items(),
                                              key=lambda kv: -kv[1])) or UNKNOWN


class _BaseSession:
    """Общая логика обработки кадров: подтверждение, запись, журнал."""

    def __init__(self, settings: Settings, session_dir: Path,
                 detector: YoloDetector, face_engine: FaceEngine,
                 face_db: FaceDB, source_label: str):
        self.settings = settings
        self.session_dir = Path(session_dir)
        self.detector = detector
        self.face_engine = face_engine
        self.face_db = face_db
        self.source_label = source_label

        self.started_at = datetime.now()
        self.finished_at: datetime | None = None
        self.status = "idle"
        self.error: str | None = None
        self.incidents: list[Incident] = []
        self.report_paths: dict[str, str] = {}

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._frame_idx = 0
        self._fps = 0.0
        self._last_tick = time.time()
        self._latest: np.ndarray | None = None

        self._writer: cv2.VideoWriter | None = None
        self._full_writer: cv2.VideoWriter | None = None
        self._size: tuple[int, int] | None = None
        self._current: Incident | None = None
        self._current_path: Path | None = None
        self._last_seen = 0.0
        self._hits: dict[str, int] = {}
        self._misses: dict[str, int] = {}
        self._detections: list = []
        self._pre: deque = deque(maxlen=900)
        self._out_fps = 20.0
        self._progress = 0.0

        # Для файла время считаем по номеру кадра: обработка идёт быстрее
        # реального времени, и отметки нарушений иначе «съезжают».
        self._virtual_clock = False
        self._src_fps = 25.0
        self._clock_base = time.time()

    # ── состояние ───────────────────────────────────────────────────────────
    def is_busy(self) -> bool:
        return self.status in ("monitoring", "analyzing")

    def is_finished(self) -> bool:
        return self.status in ("done", "error")

    def status_text(self) -> str:
        return {
            "idle": "ожидание",
            "monitoring": "мониторинг",
            "analyzing": "анализ нарушителей",
            "done": "завершено",
            "error": "ошибка",
        }.get(self.status, self.status)

    @property
    def progress(self) -> float:
        return getattr(self, "_progress", 0.0)

    def latest_frame(self):
        with self._lock:
            return None if self._latest is None else self._latest.copy()

    # ── журнал ──────────────────────────────────────────────────────────────
    def journal_rows(self) -> list[dict]:
        with self._lock:
            incidents = list(self.incidents)
            current = self._current
        rows = []
        for inc in incidents:
            rows.append(self._row(inc))
        if current is not None:
            rows.append(self._row(current))
        return rows

    @staticmethod
    def _row(inc: Incident) -> dict:
        return {
            "Время": f"{fmt_hms(inc.start)} - {fmt_hms(inc.end)}",
            "Тип": inc.type_label(),
            "Длительность": f"{inc.duration:.0f} с",
            "Нарушитель": inc.violators(),
            "Статус": inc.status,
        }

    def type_counts(self) -> dict[str, int]:
        with self._lock:
            incidents = list(self.incidents)
        counts: dict[str, int] = {}
        for inc in incidents:
            for cls in inc.classes:
                label = VIOLATIONS.get(cls, {}).get("label", cls)
                counts[label] = counts.get(label, 0) + 1
        return counts

    def video_options(self) -> list[tuple[str, Path]]:
        with self._lock:
            incidents = list(self.incidents)
        options = []
        for idx, inc in enumerate(incidents, 1):
            if inc.path and Path(inc.path).exists():
                options.append((f"№{idx} · {inc.type_label()} · "
                                f"{fmt_hms(inc.start)}", Path(inc.path)))
        return options

    def full_video(self) -> Path | None:
        path = self.session_dir / "source" / "full.mp4"
        return path if path.exists() and path.stat().st_size > 0 else None

    def clear_journal(self):
        with self._lock:
            self.incidents.clear()

    def request_stop(self):
        self._stop.set()

    # ── запись ──────────────────────────────────────────────────────────────
    def _ensure_writers(self, frame: np.ndarray):
        if self._size is None:
            self._size = (frame.shape[1], frame.shape[0])
        if self._full_writer is None:
            path = self.session_dir / "source" / "full.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            self._full_writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), self._out_fps, self._size)

    def _fit(self, frame: np.ndarray) -> np.ndarray:
        if self._size is None or (frame.shape[1], frame.shape[0]) == self._size:
            return frame
        return cv2.resize(frame, self._size)

    def _start_segment(self, now: float):
        stamp = datetime.fromtimestamp(now)
        name = f"seg_{stamp:%Y%m%d_%H%M%S}_{len(self.incidents):03d}.mp4"
        path = self.session_dir / "segments" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        self._current_path = path
        self._writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                       self._out_fps, self._size)
        self._current = Incident(start=stamp, end=stamp, status="идёт")

        # добираем буфер «до» — последние buffer_after секунд
        for ts, jpeg in list(self._pre):
            if now - ts > self.settings.buffer_after:
                continue
            frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            self._writer.write(self._fit(frame))

    def _finish_segment(self, now: float):
        if self._current is None:
            return
        # конец нарушения — последнее подтверждение, буфер в длительность не входит
        self._current.end = datetime.fromtimestamp(self._last_seen or now)
        self._current.status = "готово"
        if self._writer is not None:
            self._writer.release()
            self._writer = None

        inc, path = self._current, self._current_path
        self._current, self._current_path = None, None
        if path is None or not path.exists():
            return
        if inc.duration < self.settings.min_duration:
            path.unlink(missing_ok=True)
            return
        inc.path = path
        inc.samples = inc.samples[:MAX_SAMPLES]
        with self._lock:
            self.incidents.append(inc)

    # ── обработка кадра ─────────────────────────────────────────────────────
    def _annotate(self, frame: np.ndarray, detections) -> np.ndarray:
        view = frame.copy()
        h, w = view.shape[:2]

        # Адаптивный размер шрифта под разрешение видео (чтобы не был огромным на низком разрешении)
        box_font_size = max(14, int(w * 0.016))
        status_font_size = max(16, int(w * 0.020))
        box_font = self._load_font(box_font_size)
        status_font = self._load_font(status_font_size)

        # 1. Сначала рисуем рамки детекций средствами OpenCV
        for det in detections:
            color = VIOLATIONS.get(det.cls_name, {}).get("color", (0, 255, 0))
            x1, y1, x2, y2 = det.box
            cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)

        # 2. Переводим в PIL для отрисовки кириллицы
        pil_img = Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        for det in detections:
            bgr = VIOLATIONS.get(det.cls_name, {}).get("color", (0, 255, 0))
            rgb = (bgr[2], bgr[1], bgr[0])
            x1, y1, _, _ = det.box
            text = f"{det.violation} {det.conf:.0%}"

            bbox = draw.textbbox((0, 0), text, font=box_font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            pad = 4
            bg_y1 = max(0, y1 - th - pad * 2)
            bg_y2 = max(th + pad * 2, y1)
            draw.rectangle([x1, bg_y1, x1 + tw + pad * 2, bg_y2], fill=rgb)
            draw.text((x1 + pad, bg_y1 + pad), text, font=box_font, fill=(255, 255, 255))

        status = "ЗАПИСЬ НАРУШЕНИЯ" if self._writer is not None else "Наблюдение"
        status_text = f"{status} · {self._fps:.1f} FPS"
        status_rgb = (230, 40, 40) if self._writer is not None else (0, 200, 70)
        draw.text((14, 12), status_text, font=status_font, fill=status_rgb)

        return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    def handle_frame(self, frame: np.ndarray) -> np.ndarray:
        """Обрабатывает кадр и возвращает аннотированную копию."""
        now = self._clock()
        self._tick_fps(now)
        self._ensure_writers(frame)

        self._frame_idx += 1
        if self._frame_idx % max(1, self.settings.frame_skip) == 1:
            found = self.detector.predict(frame, self.settings.conf_th)
            self._detections = [d for d in found
                                if d.cls_name in self.settings.classes]
            self._update_confirmation(self._detections, frame, now)
        detections = self._detections

        view = self._annotate(frame, detections)

        if self._full_writer is not None:
            self._full_writer.write(self._fit(view))
        # буфер «до» храним в JPEG: сотни кадров 720p в памяти слишком дороги
        ok, jpeg = cv2.imencode(".jpg", self._fit(view),
                                [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            self._pre.append((now, jpeg.tobytes()))

        if self._writer is not None:
            self._writer.write(self._fit(view))

        if (self._current is not None and self._last_seen
                and now - self._last_seen > self.settings.buffer_after):
            self._finish_segment(now)

        with self._lock:
            self._latest = view
        return view

    def _clock(self) -> float:
        """Время кадра: реальное для потока, расчётное по FPS для файла."""
        if not self._virtual_clock:
            return time.time()
        return self._clock_base + self._frame_idx / max(1.0, self._src_fps)

    def _tick_fps(self, now: float):
        if self._virtual_clock:
            self._fps = self._src_fps
            return
        delta = now - self._last_tick
        if delta <= 0:
            return
        inst = 1.0 / delta
        self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst
        self._last_tick = now

    def _update_confirmation(self, detections, frame: np.ndarray, now: float):
        active = {d.cls_name for d in detections}

        for cls in list(self._hits):
            if cls in active:
                self._misses[cls] = 0
            else:
                self._misses[cls] = self._misses.get(cls, 0) + 1
                # короткие пропуски детекции не должны обрывать нарушение
                if self._misses[cls] >= MISS_LIMIT:
                    self._hits[cls] = 0
                    self._misses[cls] = 0

        for cls in active:
            self._hits[cls] = self._hits.get(cls, 0) + 1

        stable = {cls for cls, hits in self._hits.items()
                  if hits >= CONFIRM_HITS and cls in self.settings.classes}

        if not stable:
            return

        self._last_seen = now
        if self._writer is None:
            self._start_segment(now)
        if self._current is not None:
            for det in detections:
                if det.cls_name in stable:
                    self._current.classes.add(det.cls_name)
                    self._current.categories.add(det.violation)
            if len(self._current.samples) < MAX_SAMPLES:
                    # для поиска лица берём кадр пореже, чтобы не тормозить поток
                    if len(self._current.samples) == 0 or self._frame_idx % 4 == 0:
                        self._current.samples.append((frame.copy(),
                                                      list(detections)))

    # ── анализ нарушителей ──────────────────────────────────────────────────
    def _people_near(self, frame: np.ndarray, detections):
        """Лица рядом с рамками нарушений: (имя, сходство, кроп)."""
        if frame is None or not detections:
            return []
        h, w = frame.shape[:2]
        faces = self.face_engine.find(frame)
        found: list[tuple[float, str, str, float, np.ndarray]] = []

        for face in faces:
            fx1, fy1, fx2, fy2 = (int(v) for v in face.bbox)
            fw, fh = max(1, fx2 - fx1), max(1, fy2 - fy1)
            fcx, fcy = (fx1 + fx2) / 2, (fy1 + fy2) / 2

            best_dist = None
            best_cls = None
            for det in detections:
                bx1, by1, bx2, by2 = det.box
                bw = max((bx2 - bx1) * FACE_PAD, fw * 3.0)
                bh = max((by2 - by1) * FACE_PAD, fh * 3.5)
                cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
                zx1, zx2 = max(0, cx - bw / 2), min(w, cx + bw / 2)
                zy1, zy2 = max(0, cy - bh * 0.85), min(h, cy + bh * 0.35)
                if not (fx1 < zx2 and fx2 > zx1 and fy1 < zy2 and fy2 > zy1):
                    continue
                dist = float(np.hypot(fcx - cx, fcy - cy))
                if best_dist is None or dist < best_dist:
                    best_dist, best_cls = dist, det.cls_name

            if best_dist is None:
                continue

            name, score = self.face_db.match(face.embedding,
                                             self.settings.face_th)
            pad_x, pad_y = int(fw * 0.25), int(fh * 0.25)
            crop = frame[max(0, fy1 - pad_y):min(h, fy2 + pad_y),
                         max(0, fx1 - pad_x):min(w, fx2 + pad_x)].copy()
            if crop.size:
                found.append((best_dist, best_cls, name, score, crop))

        # ближайшее к предмету лицо — первым
        found.sort(key=lambda item: item[0])
        return [(cls, name, score, crop)
                for _, cls, name, score, crop in found]

    def _analyze(self):
        self.status = "analyzing"
        with self._lock:
            incidents = list(self.incidents)
        total = max(1, len(incidents))
        for idx, inc in enumerate(incidents, 1):
            best: dict[str, float] = {}
            best_crop = None
            best_score = -1.0
            for frame, detections in inc.samples:
                for cls, name, score, crop in self._people_near(frame, detections):
                    if cls not in inc.classes:
                        continue
                    if best_crop is None or (name != UNKNOWN and score > best_score):
                        best_crop, best_score = crop, score
                    if name == UNKNOWN:
                        continue
                    if name not in best or score > best[name]:
                        best[name] = score
            inc.people = best
            inc.status = "готово"

            if best_crop is not None and inc.path is not None:
                face_path = (self.session_dir / "faces" /
                             inc.path.name.replace("seg_", "face_").replace(".mp4", ".jpg"))
                if imwrite_unicode(face_path, best_crop):
                    inc.face_path = face_path
            inc.samples = []
            self._progress = idx / total

        self.report_paths = build_reports(self.session_dir, incidents,
                                          self.started_at, self.source_label,
                                          self.settings)

    def _finalize(self):
        if self.status in ("analyzing", "done", "error"):
            return
        self.status = "analyzing"
        if self._writer is not None:
            self._finish_segment(self._clock())
        if self._full_writer is not None:
            self._full_writer.release()
            self._full_writer = None
        try:
            self._analyze()
        except Exception as exc:  # noqa: BLE001
            self.error = f"Ошибка анализа: {exc}"
        self.finished_at = datetime.now()
        self.status = "error" if self.error else "done"
        self._progress = 1.0


class MonitorSession(_BaseSession):
    """Сессия для видеофайла или URL-потока."""

    def __init__(self, settings: Settings, kind: str, source, session_dir: Path,
                 detector: YoloDetector, face_engine: FaceEngine,
                 face_db: FaceDB, source_label: str = ""):
        super().__init__(settings, session_dir, detector, face_engine, face_db,
                         source_label)
        self.kind = kind
        self.source = source
        self._thread: threading.Thread | None = None
        self._progress = 0.0

    def start(self):
        self.status = "monitoring"
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _open(self):
        source = self.source
        if self.kind == "url":
            return cv2.VideoCapture(str(source))
        return cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)

    def _run(self):
        cap = self._open()
        if not cap.isOpened():
            self.error = f"Не удалось открыть источник: {self.source}"
            self.status = "error"
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self._out_fps = float(min(30.0, max(10.0, fps)))
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        live = self.kind == "url" and total <= 0

        if not live:
            self._src_fps = float(fps)
            self._virtual_clock = True
            self._clock_base = time.time()

        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    if live:
                        time.sleep(0.05)
                        continue
                    break
                self.handle_frame(frame)
                if total > 0:
                    self._progress = min(0.99, cap.get(cv2.CAP_PROP_POS_FRAMES) / total)
        finally:
            cap.release()
            self._finalize()


class WebcamController:
    """Мост между потоком WebRTC и сессией мониторинга."""

    def __init__(self, detector: YoloDetector, face_engine: FaceEngine,
                 face_db: FaceDB):
        self.detector = detector
        self.face_engine = face_engine
        self.face_db = face_db
        self.settings = Settings()
        self.monitor: MonitorSession | None = None
        self._lock = threading.Lock()

    def configure(self, settings: Settings):
        with self._lock:
            self.settings = settings
            if self.monitor is not None:
                self.monitor.settings = settings

    def start(self):
        with self._lock:
            if self.monitor is not None and self.monitor.is_busy():
                return
            session_dir = new_session_dir()
            self.monitor = MonitorSession(
                self.settings, "webcam", 0, session_dir,
                self.detector, self.face_engine, self.face_db,
                source_label="Веб-камера")
            self.monitor.status = "monitoring"
            self.monitor._out_fps = 20.0

    def stop(self):
        with self._lock:
            monitor = self.monitor
        if monitor is not None and monitor.status == "monitoring":
            threading.Thread(target=monitor._finalize, daemon=True).start()

    def reset(self):
        with self._lock:
            self.monitor = None

    def process(self, frame: np.ndarray) -> np.ndarray:
        monitor = self.monitor
        if monitor is None or monitor.status != "monitoring":
            return frame
        return monitor.handle_frame(frame)
