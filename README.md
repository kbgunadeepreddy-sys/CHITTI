# CHITTI - Local Multimodal AI Desktop OS Agent

Zero-cost, offline-capable, JARVIS-inspired Windows desktop AI agent accelerated by local NVIDIA CUDA GPUs.

## Architecture
- src/voice_assistant.py: Master conversational router, Win32 global hotkeys (Ctrl+Shift, Ctrl+Space, Ctrl+Alt+C), and mid-sentence voice interruption.
- src/audio/transcriber.py: CUDA-accelerated faster-whisper (small, float16) speech engine with CSE/technical domain vocabulary tuning.
- src/vision/camera_analyst.py: Local qwen3-vl:4b multimodal engine for live screen Q&A, study note extraction, and webcam object analysis.
- src/vision/head_cursor.py: Real-time OpenCV + MediaPipe (HandLandmarker) touchless fingertip mouse controller.
- src/executor/screen_actor.py: Autonomous desktop UI executor (pyautogui, pyperclip, mss).
- src/ui/hud_overlay.py: Borderless top-center JARVIS HUD pill, system tray menu, and Copilot-style scrollable right-side response drawer.

## Quick Start
1. git clone https://github.com/kbgunadeepreddy-sys/CHITTI.git && cd CHITTI
2. python -m venv .venv && .venv\Scripts\activate
3. pip install -r requirements.txt
4. ollama pull qwen3:4b-instruct && ollama pull qwen3-vl:4b
5. python src/voice_assistant.py
