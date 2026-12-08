"""Формирование отчётов TXT и DOCX по итогам сессии."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from .config import UNKNOWN, VIOLATIONS
from .utils import fmt_hm, fmt_hms, relative_to

WIDTH = 58
DOUBLE = "=" * WIDTH
SINGLE = "-" * WIDTH


def _params(settings) -> list[tuple[str, str]]:
    return [
        ("Порог уверенности", f"{settings.conf_th:.0%}"),
        ("Обработка кадров", f"каждый {settings.frame_skip}-й кадр"),
        ("Буфер до/после", f"{settings.buffer_after:.1f} сек"),
        ("Мин. длительность", f"{settings.min_duration:.1f} сек"),
        ("Порог сходства лиц", f"{settings.face_th:.0%}"),
    ]


def _summary(incidents) -> tuple[int, int, dict[str, int]]:
    identified = unidentified = 0
    by_category: dict[str, int] = {}
    for inc in incidents:
        if inc.people:
            identified += 1
        else:
            unidentified += 1
        for cls in inc.classes:
            label = VIOLATIONS.get(cls, {}).get("label", cls)
            by_category[label] = by_category.get(label, 0) + 1
    return identified, unidentified, by_category


def build_text_report(session_dir: Path, incidents, started_at: datetime,
                      source_label: str, settings) -> str:
    session_dir = Path(session_dir)
    ended = (max((i.end for i in incidents), default=datetime.now()))
    lines: list[str] = []

    lines.append(DOUBLE)
    lines.append("ОТЧЁТ О НАРУШЕНИЯХ ДИСЦИПЛИНЫ".center(WIDTH))
    lines.append(f"Дата: {started_at:%Y-%m-%d}".center(WIDTH))
    lines.append(f"Время мониторинга: {fmt_hm(started_at)} - {fmt_hm(ended)}".center(WIDTH))
    lines.append(SINGLE)
    lines.append("ПАРАМЕТРЫ СИСТЕМЫ:")
    lines.append(f"  {'Источник:':<24}{source_label}")
    for name, value in _params(settings):
        lines.append(f"  {name + ':':<24}{value}")
    lines.append(f"  {'Подтверждений старта:':<24}2 подряд")
    lines.append(DOUBLE)
    lines.append("")

    identified, unidentified, by_category = _summary(incidents)

    if not incidents:
        lines.append("Нарушений не зафиксировано.")
        lines.append(SINGLE)
    else:
        for idx, inc in enumerate(incidents, 1):
            classes = ", ".join(sorted(inc.classes))
            type_str = inc.type_label()
            if classes:
                type_str = f"{type_str} ({classes})"

            names = sorted(inc.people.items(), key=lambda kv: -kv[1])
            if names:
                violator = ", ".join(n for n, _ in names)
                conf = ", ".join(f"{s:.0%}" for _, s in names)
            else:
                violator, conf = UNKNOWN, "—"

            video = (relative_to(inc.path, session_dir) if inc.path else "—")
            face = (relative_to(inc.face_path, session_dir) if inc.face_path else "—")

            lines.append(f"№{idx}. НАРУШЕНИЕ")
            lines.append(SINGLE)
            lines.append(f"{'Время:':<16}{fmt_hms(inc.start)} - "
                         f"{fmt_hms(inc.end)} ({inc.duration:.0f} сек)")
            lines.append(f"{'Тип:':<16}{type_str}")
            lines.append(f"{'Нарушитель:':<16}{violator}")
            lines.append(f"{'Видеозапись:':<16}{video}")
            lines.append(f"{'Фото лица:':<16}{face}")
            lines.append(f"{'Уверенность:':<16}{conf}")
            lines.append(SINGLE)
            lines.append("")

    lines.append(DOUBLE)
    lines.append("ИТОГО".center(WIDTH))
    lines.append(DOUBLE)
    lines.append(f"{'Всего нарушений:':<28}{len(incidents)}")
    lines.append(f"{'Идентифицировано:':<28}{identified}")
    lines.append(f"{'Не идентифицировано:':<28}{unidentified}")
    lines.append("")
    lines.append("По типам:")
    for label in (rule["label"] for rule in VIOLATIONS.values()):
        lines.append(f"  - {label + ':':<27}{by_category.get(label, 0)}")
    lines.append(DOUBLE)

    return "\n".join(lines)


def _build_docx(path: Path, session_dir: Path, incidents, started_at: datetime,
                source_label: str, settings, text: str):
    from docx import Document
    from docx.shared import Cm, Pt

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)

    head = doc.add_heading("Отчёт о нарушениях дисциплины", level=1)
    head.alignment = 1
    doc.add_paragraph(f"Дата: {started_at:%d.%m.%Y}. "
                      f"Мониторинг: {fmt_hm(started_at)} - "
                      f"{fmt_hm(max((i.end for i in incidents), default=started_at))}.")
    doc.add_paragraph(f"Источник видео: {source_label}")

    table = doc.add_table(rows=1, cols=2)
    table.style = "Light Grid Accent 1"
    table.rows[0].cells[0].text = "Параметр"
    table.rows[0].cells[1].text = "Значение"
    for name, value in _params(settings):
        cells = table.add_row().cells
        cells[0].text, cells[1].text = name, value

    doc.add_paragraph()
    if not incidents:
        doc.add_paragraph("Нарушений не зафиксировано.")
    else:
        doc.add_heading("Зафиксированные нарушения", level=2)
        for idx, inc in enumerate(incidents, 1):
            names = sorted(inc.people.items(), key=lambda kv: -kv[1])
            violator = ", ".join(n for n, _ in names) or UNKNOWN
            conf = ", ".join(f"{s:.0%}" for _, s in names) or "—"

            doc.add_heading(f"№{idx}. {inc.type_label()}", level=3)
            info = doc.add_paragraph()
            info.add_run("Время: ").bold = True
            info.add_run(f"{fmt_hms(inc.start)} - {fmt_hms(inc.end)} "
                         f"({inc.duration:.0f} сек)\n")
            info.add_run("Нарушитель: ").bold = True
            info.add_run(f"{violator}\n")
            info.add_run("Уверенность: ").bold = True
            info.add_run(f"{conf}\n")
            if inc.path:
                info.add_run("Видеозапись: ").bold = True
                info.add_run(relative_to(inc.path, session_dir) + "\n")
            if inc.face_path and Path(inc.face_path).exists():
                info.add_run("Фото лица:").bold = True
                doc.add_picture(str(inc.face_path), width=Cm(4.5))

    doc.add_heading("Итоги", level=2)
    doc.add_paragraph(text.split("ИТОГО")[-1].replace(DOUBLE, "").strip(),
                      style=None)
    doc.save(str(path))


def build_reports(session_dir: Path, incidents, started_at: datetime,
                  source_label: str, settings) -> dict[str, str]:
    """Сохраняет report.txt и report.docx, возвращает пути."""
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)

    text = build_text_report(session_dir, incidents, started_at,
                             source_label, settings)
    txt_path = session_dir / "report.txt"
    txt_path.write_text(text, encoding="utf-8")

    docx_path = session_dir / "report.docx"
    try:
        _build_docx(docx_path, session_dir, incidents, started_at,
                    source_label, settings, text)
    except Exception:  # noqa: BLE001 - отчёт TXT остаётся доступным
        docx_path = None

    paths = {"txt": str(txt_path)}
    if docx_path is not None:
        paths["docx"] = str(docx_path)
    return paths
