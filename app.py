"""Система мониторинга дисциплины на занятиях — Streamlit-интерфейс.

Запуск: streamlit run app.py
"""

from functools import partial
from pathlib import Path

import av
import cv2
import pandas as pd
import streamlit as st
import altair as alt
    
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from modules.config import (DEFAULT_BUFFER_AFTER, DEFAULT_CONF,
                            DEFAULT_FACE_TH, DEFAULT_FRAME_SKIP,
                            DEFAULT_MIN_DURATION, IMAGE_TYPES, MODEL_PATH,
                            UNKNOWN, VIOLATIONS)
from modules.detector import YoloDetector
from modules.faces import FaceDB, FaceEngine
from modules.report import build_reports
from modules.tracker import MonitorSession, Settings, WebcamController
from modules.utils import decode_image, new_session_dir, safe_filename

st.set_page_config(
    page_title="Мониторинг дисциплины",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

RTC_CONFIGURATION = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}


@st.cache_resource(show_spinner="Загружаю модель нарушений...")
def get_detector():
    return YoloDetector(MODEL_PATH)


@st.cache_resource(show_spinner="Загружаю модель лиц...")
def get_face_engine():
    return FaceEngine()


@st.cache_resource(show_spinner="Загружаю базу лиц...")
def get_face_db():
    return FaceDB(face_engine=get_face_engine())


class WebcamProcessor(VideoProcessorBase):
    """Обработчик кадров WebRTC: выполняется в отдельном потоке."""

    def __init__(self, controller):
        self.controller = controller

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        out = self.controller.process(img)
        return av.VideoFrame.from_ndarray(out, format="bgr24")

    def on_ended(self):
        self.controller.stop()


def init_state():
    if "webcam_controller" not in st.session_state:
        st.session_state.webcam_controller = WebcamController(
            get_detector(), get_face_engine(), get_face_db())
    if "monitor" not in st.session_state:
        st.session_state.monitor = None
    if "last_monitor" not in st.session_state:
        st.session_state.last_monitor = None
    if "webcam_factory" not in st.session_state:
        st.session_state.webcam_factory = partial(
            WebcamProcessor, controller=st.session_state.webcam_controller)


def monitor_for(source_kind):
    if source_kind == "Веб-камера":
        return st.session_state.webcam_controller.monitor
    return st.session_state.monitor


def any_busy_monitor():
    for monitor in (st.session_state.get("monitor"),
                    st.session_state.webcam_controller.monitor):
        if monitor is not None and monitor.is_busy():
            return monitor
    return None


def remember(monitor):
    if monitor is not None and st.session_state.get("last_monitor") is not monitor:
        st.session_state.last_monitor = monitor


def save_uploaded(uploaded, session_dir):
    path = Path(session_dir) / "source" / safe_filename(uploaded.name)
    path.write_bytes(uploaded.getvalue())
    return path


def render_video_frame(monitor):
    if monitor is None:
        st.info("Выберите источник видео и запустите мониторинг.")
        return
    frame = monitor.latest_frame()
    if frame is not None:
        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB",
                 width="stretch")
    else:
        st.info("Ожидание кадров...")
    if monitor.is_busy():
        st.progress(min(1.0, max(0.0, monitor.progress)),
                    text=f"{monitor.status_text()}...")
    else:
        st.caption(f"Статус: {monitor.status_text()}")
    if monitor.error:
        st.error(monitor.error)


@st.fragment(run_every=0.4)
def render_video_live():
    monitor = st.session_state.get("monitor")
    if monitor is None:
        render_video_frame(None)
        return
    if not monitor.is_busy():
        st.rerun(scope="app")
        return
    render_video_frame(monitor)


def render_journal_body(monitor):
    st.subheader("Журнал нарушений")
    if monitor is None:
        st.info("Журнал пуст. Запустите мониторинг.")
        return

    rows = monitor.journal_rows()
    if rows:
        frame = pd.DataFrame(rows)
        st.dataframe(frame, hide_index=True, width="stretch",
                     height=min(430, 70 + 35 * len(rows)))
        active = sum(1 for r in rows if r["Статус"] == "идёт")
        done = sum(1 for r in rows if r["Статус"] == "готово")
        c1, c2, c3 = st.columns(3)
        c1.metric("Всего", len(rows))
        c2.metric("Идёт", active)
        c3.metric("Готово", done)
        counts = monitor.type_counts()
        if counts:
            chart = pd.DataFrame({
                "Тип": list(counts),
                "Количество": list(counts.values()),
            })
            bar = (
                alt.Chart(chart)
                .mark_bar(color="#0068c9", size=18)
                .encode(
                    x=alt.X("Количество:Q", title=None, axis=alt.Axis(tickMinStep=1)),
                    y=alt.Y("Тип:N", title=None, sort="-x"),
                )
                .properties(height=36 * len(counts) + 25)
            )
            st.altair_chart(bar, use_container_width=True)

    else:
        st.info("Нарушений пока нет.")

    caption = f"Статус: {monitor.status_text()}"
    if monitor.status in ("monitoring", "analyzing"):
        caption += f" · {monitor.progress * 100:.0f}%"
    st.caption(caption)
    if monitor.error:
        st.error(monitor.error)


@st.fragment(run_every=1.0)
def render_journal_live():
    monitor = st.session_state.get("last_monitor")
    if monitor is None:
        render_journal_body(None)
        return
    if not monitor.is_busy():
        st.rerun(scope="app")
        return
    render_journal_body(monitor)




def render_downloads(monitor):
    if monitor is None:
        return

    st.subheader("Отчёт и файлы")
    if monitor.is_busy():
        st.info("Файлы для скачивания появятся после остановки видео и завершения анализа.")
        return

    paths = monitor.report_paths or {}
    docx_path = Path(paths["docx"]) if paths.get("docx") else None
    txt_path = Path(paths["txt"]) if paths.get("txt") else None
    suffix = monitor.session_dir.name

    # Кнопки Word и TXT в один ряд
    c_doc, c_txt = st.columns(2)
    with c_doc:
        if docx_path and docx_path.exists():
            st.download_button(
                "Скачать отчёт Word",
                data=docx_path.read_bytes(),
                file_name="report.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                width="stretch",
                key=f"download_docx_{suffix}",
            )
    with c_txt:
        if txt_path and txt_path.exists():
            st.download_button(
                "Скачать отчёт TXT",
                data=txt_path.read_bytes(),
                file_name="report.txt",
                mime="text/plain",
                width="stretch",
                key=f"download_txt_{suffix}",
            )

    videos = monitor.video_options()
    if videos:
        labels = [label for label, _path in videos]
        choice = st.selectbox("Видеофрагмент нарушения", labels,
                              key=f"violation_video_choice_{suffix}")
        path = dict(videos)[choice]
        st.download_button(
            "Скачать выбранный видеофрагмент",
            data=path.read_bytes(),
            file_name=path.name,
            mime="video/mp4",
            width="stretch",
            key=f"download_segment_{suffix}",
        )
        st.caption(f"Файл: {path.name} · {path.stat().st_size / 1e6:.1f} МБ")

    full = monitor.full_video()
    if full is not None:
        st.download_button(
            "Скачать полную запись сессии",
            data=full.read_bytes(),
            file_name=full.name,
            mime="video/mp4",
            width="stretch",
            key=f"download_full_{suffix}",
        )






def render_monitoring(source_kind, settings, uploaded, url, active):

    controller = st.session_state.webcam_controller
    controller.configure(settings)
    left, right = st.columns([1.7, 1.0], gap="large")

    with left:
        if source_kind == "Веб-камера":
            try:
                ctx = webrtc_streamer(
                    key="discipline-camera",
                    mode=WebRtcMode.SENDRECV,
                    video_processor_factory=st.session_state.webcam_factory,
                    rtc_configuration=RTC_CONFIGURATION,
                    media_stream_constraints={
                        "video": {"width": {"ideal": 1280},
                                  "height": {"ideal": 720}},
                        "audio": False,
                    },
                    async_processing=True,
                )
            except Exception as exc:  # noqa: BLE001 - компонент зависит от окружения
                st.error(f"Не удалось запустить веб-камеру: {exc}. "
                         f"Используйте видеофайл или URL.")
                ctx = None

            if ctx is not None:
                if ctx.state.playing:
                    if controller.monitor is not None and controller.monitor.is_finished():
                        controller.reset()
                        st.session_state.last_monitor = None
                    if controller.monitor is None:
                        controller.start()
                    remember(controller.monitor)
                elif (controller.monitor is not None
                    and controller.monitor.status == "monitoring"):
                    controller.stop()
                st.caption("Нажмите START и разрешите доступ к камере. "
                        "STOP останавливает запись и запускает анализ.")
        else:
            monitor = st.session_state.monitor
            if monitor is not None and monitor.is_busy():
                render_video_live()
            else:
                render_video_frame(monitor)

            # Кнопки управления видеофайлом / URL прямо под окном видео
            btn1, btn2 = st.columns(2)
            with btn1:
                if st.button("Запустить мониторинг", type="primary",
                             disabled=active or not settings.classes,
                             use_container_width=True, key="start_monitor"):
                    start_monitor(source_kind, settings, uploaded, url)
            with btn2:
                if st.button("Остановить", disabled=not active,
                             use_container_width=True, key="stop_monitor"):
                    if monitor is not None:
                        monitor.request_stop()
                    st.rerun()

    with right:
        monitor = monitor_for(source_kind)
        remember(monitor)
        if monitor is not None and monitor.is_busy():
            render_journal_live()
        else:
            render_journal_body(monitor)

        last = st.session_state.get("last_monitor")
        if st.button("Очистить журнал", disabled=active,
                            width="stretch", key="clear_journal"):
            if last is not None:
                last.clear_journal()
            st.rerun()

        st.divider()
        render_downloads(monitor)



def render_faces(face_engine, face_db):
    st.subheader("Зарегистрированные студенты")
    names = face_db.names()
    st.caption(f"В базе: {len(names)}")
    if face_db.load_error:
        st.warning(f"База загружена с ошибкой: {face_db.load_error}")

    if names:
        cols = st.columns(4)
        for i, name in enumerate(names):
            with cols[i % 4]:
                with st.container(border=False):
                    photo = face_db.photo(name)
                    if photo is not None and Path(photo).exists():
                        st.image(str(photo), width=140)
                    else:
                        st.write("Фото нет")
                    st.markdown(f"**{name}**")
                    if st.button("Удалить", key=f"delete_face_{name}"):
                        face_db.remove(name)
                        st.rerun()
    else:
        st.info("База лиц пуста. Зарегистрируйте студента ниже.")

    st.divider()
    st.subheader("Регистрация студента")

    reg_ver = st.session_state.setdefault("register_version", 0)

    name = st.text_input("Имя студента", key=f"register_name_{reg_ver}")
    files = st.file_uploader(
        "Фотографии (на каждой — ровно одно лицо)",
        type=list(IMAGE_TYPES),
        accept_multiple_files=True,
        key=f"register_files_{reg_ver}",
    )
    use_camera = st.toggle("Снять веб-камерой", key="register_camera_toggle")
    camera_photo = (
        st.camera_input("Снимок", key=f"register_camera_{reg_ver}")
        if use_camera else None
    )

    if st.button("Зарегистрировать", type="primary", key="register_button"):
        images = [decode_image(f.getvalue()) for f in files or []]
        if camera_photo is not None:
            images.append(decode_image(camera_photo.getvalue()))
        images = [img for img in images if img is not None]

        if not name.strip():
            st.error("Укажите имя студента.")
        elif not images:
            st.error("Добавьте хотя бы одну фотографию.")
        else:
            with st.spinner("Ищу лица и считаю эмбеддинги..."):
                count, errors = face_db.register(name.strip(), images, face_engine)
            if count:
                # Увеличиваем версию ключей — и имя, и фото сбросятся автоматически
                st.session_state["register_version"] = reg_ver + 1
                st.session_state["register_success_msg"] = (
                    f"Студент «{name.strip()}» зарегистрирован по {count} фото."
                )
                st.rerun()
            for error in errors:
                st.warning(error)

    if "register_success_msg" in st.session_state:
        st.success(st.session_state.pop("register_success_msg"))


    st.divider()
    st.subheader("Импорт базы лиц")
    pkl = st.file_uploader("Файл face_db.pkl", type=["pkl"],
                           key="faces_db_upload")
    if pkl is not None and st.button("Загрузить базу", key="load_faces_db"):
        try:
            with st.spinner("Читаю базу..."):
                count = face_db.load_from_bytes(pkl.getvalue())
            st.success(f"Загружено студентов: {count}")
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Не удалось прочитать базу: {exc}")

    if st.button("Восстановить базу из папки students_photos",
                 key="rebuild_faces_db"):
        with st.spinner("Обрабатываю фотографии из students_photos..."):
            count = face_db.rebuild_from_students(save=True)
        st.success(f"В базе студентов: {count}")
        st.rerun()





def build_sidebar():
    st.sidebar.header("Настройки")
    busy_monitor = any_busy_monitor()
    active = busy_monitor is not None
    source_kind = st.sidebar.radio(
        "Источник видео",
        ["Веб-камера", "Видеофайл", "URL"],
        disabled=active,
        key="source_kind",
    )

    uploaded = None
    url = ""
    if source_kind == "Видеофайл":
        uploaded = st.sidebar.file_uploader(
            "Видеофайл", type=["mp4", "avi", "mov", "mkv"],
            disabled=active, key="video_upload")
        
    elif source_kind == "URL":
        url = st.sidebar.text_input(
            "URL потока или видео", placeholder="rtsp://... или https://...",
            disabled=active, key="video_url")

    st.sidebar.divider()
    st.sidebar.subheader("Параметры детекции")
    conf = st.sidebar.slider("Порог уверенности", 0.1, 1.0,
                             DEFAULT_CONF, 0.05, disabled=active,
                             key="conf_th")
    min_duration = st.sidebar.slider(
        "Минимальная длительность нарушения, с", 0.0, 10.0,
        DEFAULT_MIN_DURATION, 0.5, disabled=active, key="min_duration")
    buffer_after = st.sidebar.slider(
        "Буфер записи после нарушения, с", 1.0, 30.0,
        DEFAULT_BUFFER_AFTER, 0.5, disabled=active, key="buffer_after")
    frame_skip = st.sidebar.slider("Пропуск кадров", 1, 5,
                                   DEFAULT_FRAME_SKIP, 1, disabled=active,
                                   key="frame_skip")
    face_th = st.sidebar.slider("Порог сходства лиц", 0.1, 0.9,
                                DEFAULT_FACE_TH, 0.05, disabled=active,
                                key="face_th")

    st.sidebar.markdown("**Типы нарушений**")
    classes = []
    for cls, rule in VIOLATIONS.items():
        if st.sidebar.checkbox(rule["label"], value=True,
                               disabled=active, key=f"class_{cls}"):
            classes.append(cls)
    if not classes:
        st.sidebar.warning("Выберите хотя бы один тип нарушения.")

    settings = Settings(
        conf_th=conf,
        min_duration=min_duration,
        buffer_after=buffer_after,
        frame_skip=frame_skip,
        face_th=face_th,
        classes=tuple(classes),
    )

    st.sidebar.divider()


    st.sidebar.caption("Журнал и отчёт скачиваются в TXT и DOCX, "
                       "видеофрагменты — в MP4.")
    return source_kind, settings, uploaded, url, active


def start_monitor(source_kind, settings, uploaded, url):
    if source_kind == "Видеофайл":
        if uploaded is None:
            st.sidebar.error("Загрузите видеофайл.")
            return
        session_dir = new_session_dir()
        source = save_uploaded(uploaded, session_dir)
        kind = "file"
        label = f"Видеофайл: {uploaded.name}"
    else:
        if not str(url).strip():
            st.sidebar.error("Введите URL потока или видео.")
            return
        session_dir = new_session_dir()
        source = str(url).strip()
        kind = "url"
        label = f"URL: {source}"

    monitor = MonitorSession(
        settings, kind, source, session_dir,
        get_detector(), get_face_engine(), get_face_db(),
        source_label=label)
    st.session_state.monitor = monitor
    st.session_state.last_monitor = monitor
    monitor.start()
    st.rerun()


if not MODEL_PATH.exists():
    st.error(f"Не найдена модель: {MODEL_PATH}. Положите best.pt в папку "
             f"models/.")
    st.stop()

init_state()
face_engine = get_face_engine()
face_db = get_face_db()

source_kind, settings, uploaded, url, active = build_sidebar()

st.title("Система мониторинга дисциплины")
st.caption("Детекция нарушений в реальном времени, журнал, анализ нарушителя "
           "по лицу и отчёт Word.")

tab_monitor, tab_faces = st.tabs(
    ["Мониторинг", "База лиц"])

with tab_monitor:
    render_monitoring(source_kind, settings, uploaded, url, active)
with tab_faces:
    render_faces(face_engine, face_db)
