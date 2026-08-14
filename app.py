import sys
import threading
import numpy as np
import sounddevice as sd
import pyttsx3
from deep_translator import GoogleTranslator
from faster_whisper import WhisperModel
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QLabel, QTextEdit, QComboBox, QPushButton, QFrame
)
from PySide6.QtCore import QThread, Signal, Slot, QPropertyAnimation, QEasingCurve, Qt, QTimer
from PySide6.QtGui import QFont, QColor, QPalette, QIcon

# ─────────────────────────────────────────────
# Language maps: name → (whisper code, Google Translate code)
# ─────────────────────────────────────────────
LANGUAGES = {
    "English":              {"whisper": "en",  "google": "en"},
    "Hindi":                {"whisper": "hi",  "google": "hi"},
    "Tamil":                {"whisper": "ta",  "google": "ta"},
    "Telugu":               {"whisper": "te",  "google": "te"},
    "Spanish":              {"whisper": "es",  "google": "es"},
    "French":               {"whisper": "fr",  "google": "fr"},
    "German":               {"whisper": "de",  "google": "de"},
    "Chinese (Simplified)": {"whisper": "zh",  "google": "zh-CN"},
    "Japanese":             {"whisper": "ja",  "google": "ja"},
    "Korean":               {"whisper": "ko",  "google": "ko"},
    "Russian":              {"whisper": "ru",  "google": "ru"},
    "Arabic":               {"whisper": "ar",  "google": "ar"},
    "Portuguese":           {"whisper": "pt",  "google": "pt"},
    "Italian":              {"whisper": "it",  "google": "it"},
    "Kannada":              {"whisper": "kn",  "google": "kn"},
}

DARK_STYLE = """
QMainWindow, QWidget {
    background-color: #0d1117;
    color: #e6edf3;
    font-family: 'Segoe UI', Arial, sans-serif;
}

QLabel {
    color: #8b949e;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
}

QLabel#title {
    color: #ffffff;
    font-size: 22px;
    font-weight: 700;
    letter-spacing: 2px;
}

QLabel#subtitle {
    color: #58a6ff;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 1.5px;
}

QLabel#status_label {
    color: #3fb950;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1px;
}

QLabel#status_label[status="error"] {
    color: #f85149;
}

QLabel#status_label[status="idle"] {
    color: #8b949e;
}

QTextEdit {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    color: #c9d1d9;
    font-size: 14px;
    font-family: 'Segoe UI', Arial, sans-serif;
    padding: 12px;
    selection-background-color: #264f78;
}

QComboBox {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 8px;
    color: #c9d1d9;
    font-size: 13px;
    padding: 8px 14px;
    min-width: 160px;
}

QComboBox:hover {
    border-color: #58a6ff;
}

QComboBox::drop-down {
    border: none;
    width: 24px;
}

QComboBox::down-arrow {
    image: none;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid #8b949e;
    width: 0;
    height: 0;
    margin-right: 8px;
}

QComboBox QAbstractItemView {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 8px;
    color: #c9d1d9;
    selection-background-color: #1f6feb;
    outline: none;
}

QPushButton#start_btn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #238636, stop:1 #2ea043);
    color: #ffffff;
    border: none;
    border-radius: 10px;
    font-size: 14px;
    font-weight: 700;
    padding: 14px 28px;
    letter-spacing: 1px;
}

QPushButton#start_btn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #2ea043, stop:1 #3fb950);
}

QPushButton#start_btn:disabled {
    background-color: #21262d;
    color: #484f58;
}

QPushButton#stop_btn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #b91c1c, stop:1 #dc2626);
    color: #ffffff;
    border: none;
    border-radius: 10px;
    font-size: 14px;
    font-weight: 700;
    padding: 14px 28px;
    letter-spacing: 1px;
}

QPushButton#stop_btn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #dc2626, stop:1 #ef4444);
}

QPushButton#stop_btn:disabled {
    background-color: #21262d;
    color: #484f58;
}

QFrame#card {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 14px;
}

QFrame#divider {
    background-color: #30363d;
    max-height: 1px;
}

QFrame#mic_indicator {
    background-color: #3fb950;
    border-radius: 8px;
    min-width: 16px;
    max-width: 16px;
    min-height: 16px;
    max-height: 16px;
}

QFrame#mic_indicator[active="false"] {
    background-color: #484f58;
}

QScrollBar:vertical {
    background-color: #161b22;
    width: 8px;
    border-radius: 4px;
}

QScrollBar::handle:vertical {
    background-color: #30363d;
    border-radius: 4px;
    min-height: 20px;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""


class TranslatorWorker(QThread):
    """Background thread: audio capture → STT → translation → TTS"""
    text_recognized = Signal(str)
    text_translated = Signal(str)
    status_changed  = Signal(str)   # (message)
    error_occurred  = Signal(str)

    def __init__(self, input_lang: dict, output_lang: dict):
        super().__init__()
        self.input_lang  = input_lang
        self.output_lang = output_lang
        self.is_running  = True
        self.sample_rate = 16000
        self.duration    = 5   # seconds per chunk — more context = better accuracy

    def run(self):
        try:
            # ── Load Whisper ──────────────────────────────────
            self.status_changed.emit("Loading Whisper STT model…")
            # "base" is ~2x more accurate than "tiny" while still running on CPU
            whisper_model = WhisperModel("base", device="cpu", compute_type="int8")

            # ── TTS engine (pyttsx3 must live in this thread) ─
            tts_engine = pyttsx3.init()
            tts_engine.setProperty("rate", 165)

            self.status_changed.emit("🎙️  Listening…")

            while self.is_running:
                # ── Record ────────────────────────────────────
                audio_data = sd.rec(
                    int(self.duration * self.sample_rate),
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="float32"
                )
                sd.wait()

                if not self.is_running:
                    break

                # ── Transcribe ────────────────────────────────
                audio_np = np.squeeze(audio_data)
                segments, info = whisper_model.transcribe(
                    audio_np,
                    beam_size=5,                      # higher = more accurate
                    language=self.input_lang["whisper"],
                    vad_filter=True,                  # skip silent chunks
                    vad_parameters={
                        "min_silence_duration_ms": 400,
                        "speech_pad_ms": 200,
                    },
                    no_speech_threshold=0.6,          # suppress hallucinations on silence
                    log_prob_threshold=-1.0,          # filter low-confidence output
                    compression_ratio_threshold=2.4,  # reject repetitive/corrupted output
                    condition_on_previous_text=False, # prevent word repetition artifacts
                )

                # Only keep segments with high enough speech confidence
                good_segments = [
                    seg.text for seg in segments
                    if seg.no_speech_prob < 0.5
                ]
                transcript = " ".join(good_segments).strip()

                if not transcript:
                    continue   # silence or low-confidence — skip

                self.text_recognized.emit(transcript)

                # ── Translate ─────────────────────────────────
                try:
                    translated = GoogleTranslator(
                        source=self.input_lang["google"],
                        target=self.output_lang["google"]
                    ).translate(transcript)
                except Exception as te:
                    translated = f"[Translation error: {te}]"

                if translated:
                    self.text_translated.emit(translated)

                    # ── Speak TTS ─────────────────────────────
                    try:
                        tts_engine.say(translated)
                        tts_engine.runAndWait()
                    except Exception:
                        pass   # TTS failure is non-fatal

        except Exception as e:
            self.error_occurred.emit(str(e))

    def stop(self):
        self.is_running = False


class PulsingDot(QFrame):
    """A simple animated green/grey dot that pulses when active."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("mic_indicator")
        self.setProperty("active", "false")
        self._timer = QTimer(self)
        self._timer.setInterval(600)
        self._timer.timeout.connect(self._toggle)
        self._visible = True

    def set_active(self, active: bool):
        self.setProperty("active", "true" if active else "false")
        self.style().unpolish(self)
        self.style().polish(self)
        if active:
            self._timer.start()
        else:
            self._timer.stop()
            self.setVisible(True)

    def _toggle(self):
        self._visible = not self._visible
        self.setVisible(self._visible)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Real-Time AI Voice Translator")
        self.resize(900, 680)
        self.worker = None
        self._build_ui()

    # ── UI ──────────────────────────────────────────────────────────────
    def _build_ui(self):
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(28, 24, 28, 24)
        root_layout.setSpacing(18)
        self.setCentralWidget(root)

        # Header
        header = QVBoxLayout()
        title = QLabel("🌐  AI Voice Translator")
        title.setObjectName("title")
        sub = QLabel("Real-Time Local AI Voice Translator")
        sub.setObjectName("subtitle")
        header.addWidget(title)
        header.addWidget(sub)
        root_layout.addLayout(header)

        # Divider
        div = QFrame(); div.setObjectName("divider"); div.setFixedHeight(1)
        root_layout.addWidget(div)

        # Language selectors
        lang_card = QFrame(); lang_card.setObjectName("card")
        lang_inner = QHBoxLayout(lang_card)
        lang_inner.setContentsMargins(20, 16, 20, 16)
        lang_inner.setSpacing(12)

        lang_inner.addWidget(QLabel("FROM"))
        self.input_lang_cb = QComboBox()
        self.input_lang_cb.addItems(LANGUAGES.keys())
        self.input_lang_cb.setCurrentText("English")
        lang_inner.addWidget(self.input_lang_cb)

        arrow = QLabel("  ⟶  ")
        arrow.setAlignment(Qt.AlignCenter)
        arrow.setStyleSheet("color:#58a6ff; font-size:18px;")
        lang_inner.addWidget(arrow)

        lang_inner.addWidget(QLabel("TO"))
        self.output_lang_cb = QComboBox()
        self.output_lang_cb.addItems(LANGUAGES.keys())
        self.output_lang_cb.setCurrentText("Tamil")
        lang_inner.addWidget(self.output_lang_cb)

        lang_inner.addStretch()
        root_layout.addWidget(lang_card)

        # Text panels
        panels = QHBoxLayout(); panels.setSpacing(16)

        left  = self._make_text_panel("🎤  Recognized Speech",  "transcript")
        right = self._make_text_panel("🔤  Translation",         "translation")
        panels.addLayout(left)
        panels.addLayout(right)
        root_layout.addLayout(panels, stretch=1)

        # Status + controls
        ctrl = QHBoxLayout(); ctrl.setSpacing(14)

        self.dot = PulsingDot()
        ctrl.addWidget(self.dot)

        self.status_lbl = QLabel("Idle — press Start to begin")
        self.status_lbl.setObjectName("status_label")
        self.status_lbl.setProperty("status", "idle")
        ctrl.addWidget(self.status_lbl)
        ctrl.addStretch()

        self.start_btn = QPushButton("▶   Start Translating")
        self.start_btn.setObjectName("start_btn")
        self.start_btn.setMinimumHeight(48)
        self.start_btn.clicked.connect(self.start_translation)

        self.stop_btn = QPushButton("■   Stop")
        self.stop_btn.setObjectName("stop_btn")
        self.stop_btn.setMinimumHeight(48)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_translation)

        ctrl.addWidget(self.start_btn)
        ctrl.addWidget(self.stop_btn)
        root_layout.addLayout(ctrl)

    def _make_text_panel(self, label_text: str, attr_name: str):
        layout = QVBoxLayout(); layout.setSpacing(6)
        lbl = QLabel(label_text)
        lbl.setStyleSheet("color:#8b949e; font-size:11px; font-weight:600; letter-spacing:1px;")
        te = QTextEdit()
        te.setReadOnly(True)
        te.setPlaceholderText("Output will appear here…")
        layout.addWidget(lbl)
        layout.addWidget(te)
        setattr(self, f"{attr_name}_area", te)
        return layout

    # ── Logic ───────────────────────────────────────────────────────────
    def start_translation(self):
        input_lang  = LANGUAGES[self.input_lang_cb.currentText()]
        output_lang = LANGUAGES[self.output_lang_cb.currentText()]

        self.transcript_area.clear()
        self.translation_area.clear()

        self.worker = TranslatorWorker(input_lang, output_lang)
        self.worker.text_recognized.connect(self.append_transcript)
        self.worker.text_translated.connect(self.append_translation)
        self.worker.status_changed.connect(self.update_status)
        self.worker.error_occurred.connect(self.show_error)
        self.worker.start()

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.dot.set_active(True)
        self.update_status("Initializing models…")

    def stop_translation(self):
        if self.worker:
            self.worker.stop()
            self.worker.wait()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.dot.set_active(False)
        self._set_status("Stopped.", "idle")

    def update_status(self, msg: str):
        self._set_status(msg, "active")

    def _set_status(self, msg: str, status: str):
        self.status_lbl.setText(msg)
        self.status_lbl.setProperty("status", status)
        self.status_lbl.style().unpolish(self.status_lbl)
        self.status_lbl.style().polish(self.status_lbl)

    @Slot(str)
    def append_transcript(self, text: str):
        self.transcript_area.append(text)

    @Slot(str)
    def append_translation(self, text: str):
        self.translation_area.append(text)

    @Slot(str)
    def show_error(self, err: str):
        self._set_status(f"Error: {err[:60]}…", "error")
        self.transcript_area.append(f"\n[ERROR]: {err}")
        self.stop_translation()

    def closeEvent(self, event):
        if self.worker:
            self.worker.stop()
            self.worker.wait()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_STYLE)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
