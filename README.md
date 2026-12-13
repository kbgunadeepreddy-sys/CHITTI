# CHITTI - Local Multimodal AI Desktop Agent

A free, offline-first, JARVIS-style voice and vision assistant for Windows. It listens for a wake word, answers questions from your own notes, reads your screen and webcam, and controls the desktop and Chrome by voice. Everything runs locally on an NVIDIA GPU through [Ollama](https://ollama.com). No paid APIs.

Built by a second-year B.Tech CSE student. Supports English, Telugu and Tenglish commands.

## What works today

| Feature | How it works | File |
|---|---|---|
| Wake word + speech to text | Vosk wake word (optional), CUDA faster-whisper `small` | `src/voice_assistant.py` |
| Voice replies | Kokoro-82M neural voice, falls back to Windows SAPI | `src/audio/neural_tts.py` |
| Chat + memory | Ollama `qwen3:4b-instruct`, ChromaDB RAG over `knowledge/` with `nomic-embed-text` | `src/ai/rag_engine.py` |
| Screen and webcam Q&A | `qwen3-vl:4b` | `src/automation/vision_qa.py` |
| Desktop automation | LLM plans steps, then Windows UI Automation, with vision as fallback; retries when the screen does not change | `src/automation/screen_agent.py` |
| Chrome control | Playwright over the Chrome DevTools Protocol (tabs, page reading) | `src/automation/browser_agent.py` |
| Workspace helpers | Tailor your resume to a job description, organize Downloads | `src/automation/workspace_agent.py` |
| HUD overlay | Always-on-top status pill with a Stop button (Ctrl+Alt+P) | `src/ui/hud_overlay.py` |

Safety built in: shutdown needs a spoken "confirm" (and "cancel" aborts during the 10-second countdown), and the Stop button ends only CHITTI.

## Experimental (not wired into the assistant yet)

These modules are in the repo but nothing imports them:

- `src/vision/head_cursor.py`: fingertip mouse control with MediaPipe
- `src/executor/screen_actor.py`: vision-action loop and form auto-fill
- `src/vision/camera_analyst.py`: older screen/webcam analyst
- `src/phone_agent.py`: Android control over ADB
- `src/audio/transcriber.py`: Whisper with a CS vocabulary prompt

## Requirements

- Windows 10/11
- NVIDIA GPU with CUDA (developed on an RTX 4050, 6 GB)
- Python 3.10 or newer
- [Ollama](https://ollama.com/download)
- A microphone, and a webcam for vision features

## Setup

```bat
git clone https://github.com/kbgunadeepreddy-sys/CHITTI.git
cd CHITTI
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

ollama pull qwen3:4b-instruct
ollama pull qwen3-vl:4b
ollama pull nomic-embed-text
```

Optional extras (Vosk wake word, Kokoro voice, web search):

```bat
pip install -r requirements-optional.txt
```

For the Vosk wake word, download `vosk-model-small-en-us-0.15` from the [Vosk models page](https://alphacephei.com/vosk/models) and unzip it into `models\`. Without it CHITTI uses faster-whisper for the wake word.

## Run

```bat
start_chitti.bat
```

or, from the activated venv: `python src\voice_assistant.py`

Say "Chitti" and then a command.

Put notes, PDFs and text files in `knowledge\` and CHITTI will answer from them. Say "remember that ..." to add a note by voice.

Chrome control needs Chrome started with `--remote-debugging-port=9222`.

## Example commands

- "Chitti, what is on my screen?"
- "Chitti, what am I holding?" (webcam)
- "Chitti, youtube lo-fi music"
- "Chitti, type this: hello world"
- "Chitti, list tabs" / "Chitti, summarize this page"
- "Chitti, organize downloads"
- "Chitti, shut down", then "confirm"

## Configuration

All data paths live in `src/config.py` and are relative to the repo folder. Set the `CHITTI_HOME` environment variable to keep the database and notes somewhere else.

## Known limitations

- Windows only (UI Automation, Win32 and SAPI).
- A 4B local model is fast but makes mistakes, so check anything important before you rely on it.
- Telugu speech recognition is less accurate than English.
