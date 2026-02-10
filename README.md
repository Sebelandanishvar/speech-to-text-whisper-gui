\# Speech-to-text whisper GUI



Offline speech-to-text desktop app using OpenAI Whisper + PyQt5, with English and Persian (Farsi) support.



\## Features

\- Loads audio files (.mp3/.m4a/.wav/.flac/.aac/.ogg)

\- Offline transcription using Whisper (tiny/base/small/medium/large)

\- Chunk-based processing with progress updates

\- Saves transcript to a .txt file

\- Avoids flashing FFmpeg console windows in the packaged EXE by converting once, then reading WAV in Python



\## Requirements

\- Python 3.9+ recommended

\- FFmpeg installed and available on PATH



\## Install

```bash

pip install PyQt5 openai-whisper numpy



