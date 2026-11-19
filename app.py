"""
PyQt5 Speech-to-Text app (English) with progress

What it does
- Load an audio file (.mp3/.m4a/.wav/…)
- Transcribe offline using Whisper
- Shows progress by chunking audio (e.g., 60s chunks)
- Save transcript to .txt

Install (clean env recommended)
  pip install PyQt5 openai-whisper numpy

Also required
- FFmpeg installed and on PATH (used ONCE to convert input -> wav)

Why this version avoids flashing cmd windows (in the EXE)
- We call ffmpeg only once to convert to 16k mono wav, hidden.
- We DO NOT call whisper.load_audio() (it spawns ffmpeg internally and causes a flash).
- We read the converted WAV using Python's wave module (no subprocess).
"""

import os
import sys
import math
import shutil
import tempfile
import subprocess
from dataclasses import dataclass

import numpy as np
import whisper

if not hasattr(whisper, "load_model"):
    raise ImportError(
        "Wrong Python package named 'whisper' is installed (need the Whisper speech package).\n\n"
        "Fix:\n"
        "  pip uninstall whisper\n"
        "  pip install openai-whisper"
    )

from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtWidgets import (
    QApplication, QWidget, QPushButton, QLabel, QFileDialog, QProgressBar,
    QVBoxLayout, QHBoxLayout, QMessageBox, QTextEdit, QComboBox, QGroupBox
)
from PyQt5.QtGui import QIcon


# ---- High-DPI (do this BEFORE QApplication) ----
QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)


@dataclass
class JobConfig:
    audio_path: str
    language: str          # "en"
    model_name: str        # tiny/base/small/medium/large
    chunk_seconds: int     # e.g., 60


CREATE_NO_WINDOW = 0x08000000

_FFMPEG_EXE: str | None = None


def _subprocess_hide_window_kwargs() -> dict:
    if sys.platform == "win32":
        return {"creationflags": CREATE_NO_WINDOW}
    return {}


def _resolve_ffmpeg_executable() -> str:
    """Find a working ffmpeg (PATH, Homebrew, or imageio-ffmpeg bundle)."""
    global _FFMPEG_EXE
    if _FFMPEG_EXE:
        return _FFMPEG_EXE

    candidates: list[str] = []
    if path := shutil.which("ffmpeg"):
        candidates.append(path)
    for path in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if os.path.isfile(path) and os.access(path, os.X_OK):
            candidates.append(path)
    try:
        import imageio_ffmpeg

        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass

    hide = _subprocess_hide_window_kwargs()
    for exe in candidates:
        try:
            subprocess.run(
                [exe, "-version"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                **hide,
            )
            _FFMPEG_EXE = exe
            return exe
        except Exception:
            continue

    if sys.platform == "darwin":
        hint = (
            "Install FFmpeg, for example:\n"
            "  brew install ffmpeg\n"
            "  conda install -c conda-forge ffmpeg\n"
            "  pip install imageio-ffmpeg"
        )
    elif sys.platform == "win32":
        hint = "Install FFmpeg and add it to PATH, then restart your PC."
    else:
        hint = "Install FFmpeg and ensure it is on your PATH."

    raise RuntimeError(f"FFmpeg not found.\n\n{hint}")


def _require_ffmpeg():
    _resolve_ffmpeg_executable()


def _ffmpeg_to_wav16k_mono(src_path: str, dst_path: str):
    """
    Convert any audio to WAV, 16kHz, mono, PCM s16le.
    Run ffmpeg hidden (no flashing console).
    """
    ffmpeg = _resolve_ffmpeg_executable()
    cmd = [
        ffmpeg, "-y",
        "-i", src_path,
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        dst_path
    ]
    p = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        **_subprocess_hide_window_kwargs(),
    )
    if p.returncode != 0:
        raise RuntimeError(f"FFmpeg conversion failed:\n{p.stderr[-1500:]}")


def _load_wav_s16le_mono_16k(path: str) -> np.ndarray:
    """
    Read a WAV that is: mono, 16 kHz, 16-bit PCM, into float32 [-1, 1).
    This avoids whisper.load_audio() (which spawns ffmpeg and can flash in EXE).
    """
    import wave

    with wave.open(path, "rb") as wf:
        nch = wf.getnchannels()
        sr = wf.getframerate()
        sampwidth = wf.getsampwidth()
        nframes = wf.getnframes()

        if nch != 1:
            raise RuntimeError(f"WAV must be mono (1 channel). Got {nch}.")
        if sr != 16000:
            raise RuntimeError(f"WAV must be 16 kHz. Got {sr} Hz.")
        if sampwidth != 2:
            raise RuntimeError(f"WAV must be 16-bit PCM. Got sample width {sampwidth} bytes.")

        pcm = wf.readframes(nframes)

    audio_i16 = np.frombuffer(pcm, dtype=np.int16)
    audio_f32 = audio_i16.astype(np.float32) / 32768.0
    return audio_f32


class TranscribeWorker(QThread):
    progress = pyqtSignal(int)       # 0..100
    status = pyqtSignal(str)
    result_text = pyqtSignal(str)
    error = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, cfg: JobConfig):
        super().__init__()
        self.cfg = cfg
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            _require_ffmpeg()

            self.status.emit("Loading Whisper model…")
            self.progress.emit(0)

            model = whisper.load_model(self.cfg.model_name)

            with tempfile.TemporaryDirectory() as td:
                wav_path = os.path.join(td, "input_16k_mono.wav")

                self.status.emit("Converting audio (FFmpeg)…")
                _ffmpeg_to_wav16k_mono(self.cfg.audio_path, wav_path)

                # Load whole audio as float32 numpy array at 16kHz WITHOUT whisper.load_audio()
                self.status.emit("Loading audio…")
                audio = _load_wav_s16le_mono_16k(wav_path)
                if audio is None or len(audio) == 0:
                    raise RuntimeError("Audio load failed (empty after conversion).")

                sr = 16000
                chunk_samples = int(self.cfg.chunk_seconds * sr)
                n_chunks = max(1, math.ceil(len(audio) / chunk_samples))

                full_text_parts = []

                for i in range(n_chunks):
                    if self._cancel:
                        self.status.emit("Cancelled.")
                        self.progress.emit(0)
                        self.finished.emit()
                        return

                    start = i * chunk_samples
                    end = min((i + 1) * chunk_samples, len(audio))
                    chunk_audio = audio[start:end]

                    pct = int((i / n_chunks) * 100)
                    self.progress.emit(pct)
                    self.status.emit(f"Transcribing chunk {i+1}/{n_chunks} ({pct}%)…")

                    # Whisper accepts numpy audio directly
                    res = model.transcribe(
                        chunk_audio,
                        language=self.cfg.language,
                        fp16=False
                    )

                    text = (res.get("text") or "").strip()
                    if text:
                        full_text_parts.append(text)

                self.progress.emit(100)
                self.status.emit("Done (100%).")

                final_text = "\n".join(full_text_parts).strip()
                self.result_text.emit(final_text)
                self.finished.emit()

        except Exception as e:
            self.error.emit(str(e))


class SpeechToTextApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Speech-to-text (English) — Whisper")
        self.setWindowIcon(QIcon("audio_text.ico"))
        self.setMinimumSize(740, 520)

        self.audio_path = None
        self.worker = None

        # --- Top controls ---
        self.btn_load = QPushButton("Load audio…")
        self.btn_load.clicked.connect(self.load_audio)

        self.lbl_file = QLabel("No file selected.")
        self.lbl_file.setWordWrap(True)

        # Model selection
        self.cmb_model = QComboBox()
        for m in ["tiny", "base", "small", "medium", "large"]:
            self.cmb_model.addItem(m, m)
        self.cmb_model.setCurrentText("base")

        # Chunk size
        self.cmb_chunk = QComboBox()
        for sec in [30, 60, 90, 120]:
            self.cmb_chunk.addItem(f"{sec} seconds", sec)
        self.cmb_chunk.setCurrentIndex(1)  # 60s

        self.btn_start = QPushButton("Transcribe")
        self.btn_start.clicked.connect(self.start_transcribe)
        self.btn_start.setEnabled(False)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.cancel_job)
        self.btn_cancel.setEnabled(False)

        # Progress
        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.lbl_status = QLabel("Waiting…")

        # Output
        self.txt_out = QTextEdit()
        self.txt_out.setPlaceholderText("Transcript will appear here…")

        self.btn_save = QPushButton("Save transcript…")
        self.btn_save.clicked.connect(self.save_transcript)
        self.btn_save.setEnabled(False)

        # --- Layout ---
        file_box = QGroupBox("Audio")
        file_layout = QVBoxLayout()
        row1 = QHBoxLayout()
        row1.addWidget(self.btn_load)
        row1.addWidget(self.lbl_file, 1)
        file_layout.addLayout(row1)
        file_box.setLayout(file_layout)

        opts_box = QGroupBox("Options")
        opts_layout = QHBoxLayout()
        opts_layout.addWidget(QLabel("Model:"))
        opts_layout.addWidget(self.cmb_model)
        opts_layout.addSpacing(12)
        opts_layout.addWidget(QLabel("Chunk:"))
        opts_layout.addWidget(self.cmb_chunk)
        opts_layout.addStretch(1)
        opts_box.setLayout(opts_layout)

        run_layout = QHBoxLayout()
        run_layout.addWidget(self.btn_start)
        run_layout.addWidget(self.btn_cancel)
        run_layout.addStretch(1)
        run_layout.addWidget(self.btn_save)

        main = QVBoxLayout(self)
        main.addWidget(file_box)
        main.addWidget(opts_box)
        main.addLayout(run_layout)
        main.addWidget(self.progress)
        main.addWidget(self.lbl_status)
        main.addWidget(self.txt_out, 1)

    def load_audio(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select audio file",
            os.path.join(os.path.expanduser("~"), "Downloads"),
            "Audio files (*.mp3 *.m4a *.wav *.flac *.aac *.ogg);;All files (*.*)"
        )
        if not path:
            return
        self.audio_path = path
        self.lbl_file.setText(path)
        self.btn_start.setEnabled(True)
        self.txt_out.clear()
        self.btn_save.setEnabled(False)

    def start_transcribe(self):
        if not self.audio_path:
            return

        # Basic checks early (user-friendly)
        try:
            _require_ffmpeg()
        except Exception as e:
            QMessageBox.critical(self, "FFmpeg error", str(e))
            return

        cfg = JobConfig(
            audio_path=self.audio_path,
            language="en",
            model_name=self.cmb_model.currentData(),
            chunk_seconds=int(self.cmb_chunk.currentData())
        )

        self.worker = TranscribeWorker(cfg)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.status.connect(self.lbl_status.setText)
        self.worker.result_text.connect(self.on_result)
        self.worker.error.connect(self.on_error)
        self.worker.finished.connect(self.on_finished)

        self.btn_start.setEnabled(False)
        self.btn_load.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.btn_save.setEnabled(False)
        self.progress.setValue(0)
        self.lbl_status.setText("Starting…")

        self.worker.start()

    def cancel_job(self):
        if self.worker:
            self.worker.cancel()
            self.btn_cancel.setEnabled(False)
            self.lbl_status.setText("Cancelling…")

    def on_result(self, text: str):
        self.txt_out.setPlainText(text)
        self.btn_save.setEnabled(bool(text.strip()))

    def on_error(self, msg: str):
        QMessageBox.critical(self, "Transcription failed", msg)

    def on_finished(self):
        self.btn_start.setEnabled(True if self.audio_path else False)
        self.btn_load.setEnabled(True)
        self.btn_cancel.setEnabled(False)

    def save_transcript(self):
        text = self.txt_out.toPlainText().strip()
        if not text:
            return
        # Default: ~/Downloads/<audio file name>.txt
        stem = os.path.splitext(os.path.basename(self.audio_path or "transcript"))[0]
        downloads = os.path.join(os.path.expanduser("~"), "Downloads")
        default_path = os.path.join(downloads, stem + ".txt")
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save transcript", default_path, "Text file (*.txt)"
        )
        if not out_path:
            return
        if not out_path.lower().endswith(".txt"):
            out_path += ".txt"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
        QMessageBox.information(self, "Saved", f"Saved to:\n{out_path}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = SpeechToTextApp()
    win.show()
    sys.exit(app.exec_())
