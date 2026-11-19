# Speech-to-text whisper GUI

Offline speech-to-text desktop app (English) using Whisper + PyQt5.

## Features

- Loads audio files (.mp3/.m4a/.wav/.flac/.aac/.ogg); the file dialog opens in your Downloads folder
- Offline transcription using Whisper (tiny/base/small/medium/large)
- Chunk-based processing with progress updates and cancel
- Saves the transcript as `<audio file name>.txt`, defaulting to your Downloads folder
- Avoids flashing FFmpeg console windows in the packaged EXE by converting once, then reading WAV in Python

## Requirements

- Python 3.9+ recommended
- FFmpeg on PATH (macOS: `brew install ffmpeg`), or `pip install imageio-ffmpeg` as a fallback

## Install and run

```bash
pip install PyQt5 openai-whisper numpy
python app.py
```
