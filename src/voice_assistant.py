import datetime
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pyautogui
import requests
import sounddevice as sd  # type: ignore
from faster_whisper import WhisperModel  # type: ignore

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "qwen3:4b-instruct"
VISION_MODEL = "qwen3-vl:4b"
STATUS_FILE = Path(r"C:\CHITTI\status.json")
BOOT_LOG = Path(r"C:\CHITTI\chitti_boot.log")
MIC_DEVICE_INDEX = 1  # Realtek Microphone Array

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01


def log_boot(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:
        with BOOT_LOG.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


class AsyncFastTTS:
    """Guaranteed audible Windows Speech worker."""

    def __init__(self, status_cb: Any) -> None:
        self._q: queue.Queue[str] = queue.Queue()
        self._status_cb = status_cb
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self) -> None:
        while True:
            text = self._q.get()
            if not text:
                continue
            try:
                self._status_cb("Speaking", text[:60])
                ps_cmd = (
                    "Add-Type -AssemblyName System.Speech; "
                    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    "$s.Rate = 2; "
                    f"$s.Speak({json.dumps(text)});"
                )
                subprocess.run(
                    ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_cmd],
                    capture_output=True,
                    check=False,
                )
            except Exception as exc:
                log_boot(f"TTS error: {exc}")
            finally:
                if self._q.empty():
                    self._status_cb("Listening", "Ready — Say 'Chitti'")

    def say(self, text: str) -> None:
        if text.strip():
            while not self._q.empty():
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break
            self._q.put_nowait(text.strip())


class ChittiVoiceAssistant:
    def __init__(self) -> None:
        t0 = time.perf_counter()
        BOOT_LOG.write_text("", encoding="utf-8")
        self._set_hud_state("Starting", "Loading CUDA Whisper...")

        self.last_typed_text: str = ""
        self.chat_history: deque[dict[str, str]] = deque(maxlen=6)
        self.active_until: float = 0.0  # Keeps follow-up window open without repeating 'Chitti'

        self._screen_agent: Any = None
        self._vision_qa: Any = None
        self._browser_agent: Any = None
        self._workspace_agent: Any = None
        self._rag_engine: Any = None
        self._knowledge_engine: Any = None

        self.tts = AsyncFastTTS(self._set_hud_state)
        self.whisper = WhisperModel("small", device="cuda", compute_type="int8_float16")

        threading.Thread(target=self._warmup_llm, daemon=True).start()
        boot_ms = (time.perf_counter() - t0) * 1000
        log_boot(f"CHITTI READY in {boot_ms:.0f} ms. Speak now!")
        self._set_hud_state("Listening", "Ready — Say 'Chitti'")

    @property
    def screen_agent(self) -> Any:
        if self._screen_agent is None:
            from automation.screen_agent import ChittiScreenAgent
            self._screen_agent = ChittiScreenAgent(ollama_url=OLLAMA_URL, vision_model=VISION_MODEL)
        return self._screen_agent

    @property
    def vision_qa(self) -> Any:
        if self._vision_qa is None:
            from automation.vision_qa import ChittiVisionQA
            self._vision_qa = ChittiVisionQA(ollama_url=OLLAMA_URL, vision_model=VISION_MODEL)
        return self._vision_qa

    @property
    def browser_agent(self) -> Any:
        if self._browser_agent is None:
            from automation.browser_agent import ChittiBrowserAgent
            self._browser_agent = ChittiBrowserAgent()
        return self._browser_agent

    @property
    def workspace_agent(self) -> Any:
        if self._workspace_agent is None:
            from automation.workspace_agent import ChittiWorkspaceAgent
            self._workspace_agent = ChittiWorkspaceAgent(ollama_url=OLLAMA_URL, chat_model=CHAT_MODEL)
        return self._workspace_agent

    @property
    def rag_engine(self) -> Any:
        if self._rag_engine is None:
            from ai.rag_engine import ChittiRAGEngine
            self._rag_engine = ChittiRAGEngine(ollama_url=OLLAMA_URL, chat_model=CHAT_MODEL)
        return self._rag_engine

    @property
    def knowledge_engine(self) -> Any:
        if self._knowledge_engine is None:
            try:
                from ai.knowledge_engine import ChittiKnowledgeEngine  # type: ignore
                self._knowledge_engine = ChittiKnowledgeEngine(r"C:\CHITTI\knowledge")
            except Exception:
                self._knowledge_engine = False
        return self._knowledge_engine if self._knowledge_engine is not False else None

    def _set_hud_state(self, state: str, detail: str = "") -> None:
        try:
            STATUS_FILE.write_text(
                json.dumps({"state": state, "detail": detail}),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _warmup_llm(self) -> None:
        try:
            requests.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": CHAT_MODEL,
                    "prompt": "hi",
                    "stream": False,
                    "keep_alive": -1,
                    "options": {"num_ctx": 1024, "num_predict": 4},
                },
                timeout=30,
            )
            log_boot("Ollama GPU pinned.")
        except Exception as exc:
            log_boot(f"Ollama warmup skipped: {exc}")

    def speak(self, text: str) -> None:
        if text.strip():
            log_boot(f"[SPEAK]: {text}")
            self.tts.say(text)

    def _format_history(self) -> str:
        if not self.chat_history:
            return "None"
        return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in self.chat_history)

    def _launch_app_or_url(self, target: str) -> str | None:
        quick_urls: dict[str, tuple[str, str]] = {
            "youtube": ("https://www.youtube.com", "Opening YouTube."),
            "google": ("https://www.google.com", "Opening Google."),
            "gmail": ("https://mail.google.com", "Opening Gmail."),
            "github": ("https://github.com", "Opening GitHub."),
            "spotify": ("https://open.spotify.com", "Opening Spotify."),
            "chatgpt": ("https://chatgpt.com", "Opening ChatGPT."),
            "netflix": ("https://www.netflix.com", "Opening Netflix."),
            "amazon": ("https://www.amazon.in", "Opening Amazon."),
        }
        quick_apps: dict[str, tuple[list[str], str]] = {
            "whatsapp": (["explorer.exe", "shell:AppsFolder\\5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"], "Opening WhatsApp."),
            "calculator": (["calc.exe"], "Opening Calculator."),
            "notepad": (["notepad.exe"], "Opening Notepad."),
            "chrome": (["cmd", "/c", "start", "chrome"], "Opening Chrome."),
            "vs code": (["cmd", "/c", "start", "code"], "Opening VS Code."),
            "vscode": (["cmd", "/c", "start", "code"], "Opening VS Code."),
            "file explorer": (["explorer.exe"], "Opening File Explorer."),
            "explorer": (["explorer.exe"], "Opening File Explorer."),
            "settings": (["cmd", "/c", "start", "ms-settings:"], "Opening Settings."),
            "task manager": (["taskmgr.exe"], "Opening Task Manager."),
        }
        if target in quick_urls:
            url, msg = quick_urls[target]
            webbrowser.open(url)
            return msg
        if target in quick_apps:
            cmd_args, msg = quick_apps[target]
            subprocess.Popen(cmd_args, shell=False)
            return msg
        return None

    def _try_instant_fastpath(self, text: str) -> str | None:
        t = text.strip()
        low = re.sub(r"[.!?,]+$", "", t.lower()).strip()

        # Instant Real System Clock & Date (0.1 ms — never hallucinated)
        if low in ("time", "what time is it", "what is the time", "whats the time", "current time", "tell me the time"):
            now_str = datetime.datetime.now().strftime("%I:%M %p").lstrip("0")
            return f"It is {now_str}."

        if low in ("date", "what is the date", "whats the date", "today date", "todays date", "what day is it"):
            today_str = datetime.datetime.now().strftime("%A, %B %d, %Y")
            return f"Today is {today_str}."

        # Natural YouTube / Spotify / Google Search phrasing
        yt_match = re.match(r"^(?:search|play|find)\s+(.+?)\s+(?:on|in)\s+youtube$", low)
        if yt_match:
            q = urllib.parse.quote_plus(yt_match.group(1).strip())
            webbrowser.open(f"https://www.youtube.com/results?search_query={q}")
            return f"Searching YouTube for {yt_match.group(1).strip()}."

        sp_match = re.match(r"^(?:search|play|find)\s+(.+?)\s+(?:on|in)\s+spotify$", low)
        if sp_match:
            q = urllib.parse.quote_plus(sp_match.group(1).strip())
            webbrowser.open(f"https://open.spotify.com/search/{q}")
            return f"Searching Spotify for {sp_match.group(1).strip()}."

        gg_match = re.match(r"^(?:search|google)\s+(.+?)(?:\s+on\s+google)?$", low)
        if gg_match and not low.startswith(("search youtube", "search spotify", "search amazon")):
            q = urllib.parse.quote_plus(gg_match.group(1).strip())
            webbrowser.open(f"https://www.google.com/search?q={q}")
            return f"Searching Google for {gg_match.group(1).strip()}."

        # Compound commands like "open whatsapp and type hello"
        if " and " in low and low.startswith(("open ", "launch ", "start ")):
            first_part, second_part = t.split(" and ", 1)
            target = re.sub(r"^(?:open|launch|start)\s+", "", first_part.lower()).strip()
            launch_msg = self._launch_app_or_url(target)
            if launch_msg:
                sec_low = re.sub(r"[.!?,]+$", "", second_part.lower()).strip()
                if sec_low.startswith(("type ", "write ")) and len(sec_low.split()) > 1:
                    payload = second_part.strip().split(" ", 1)[1].strip()
                    time.sleep(1.2)
                    pyautogui.write(payload, interval=0.01)
                    self.last_typed_text = payload
                    return f"{launch_msg} Typed {payload}."
                return launch_msg

        if low.startswith(("open ", "launch ", "start ")):
            target = re.sub(r"^(?:open|launch|start)\s+", "", low).strip()
            launch_msg = self._launch_app_or_url(target)
            if launch_msg:
                return launch_msg
            if target.startswith("youtube "):
                q = urllib.parse.quote_plus(target[8:].strip())
                webbrowser.open(f"https://www.youtube.com/results?search_query={q}")
                return "Searching YouTube."

        direct_url = self._launch_app_or_url(low)
        if direct_url:
            return direct_url

        instant_keys: dict[str, list[str]] = {
            "f11": ["f11"],
            "full screen": ["f11"],
            "fullscreen": ["f11"],
            "escape": ["esc"],
            "esc": ["esc"],
            "enter": ["enter"],
            "press enter": ["enter"],
            "hit enter": ["enter"],
            "space": ["space"],
            "pause": ["space"],
            "play": ["space"],
            "close tab": ["ctrl", "w"],
            "ee tab teesey": ["ctrl", "w"],
            "new tab": ["ctrl", "t"],
            "switch tab": ["ctrl", "tab"],
            "next tab": ["ctrl", "tab"],
            "close window": ["alt", "f4"],
            "minimize": ["win", "down"],
            "maximize": ["win", "up"],
            "copy": ["ctrl", "c"],
            "paste": ["ctrl", "v"],
            "undo": ["ctrl", "z"],
            "save": ["ctrl", "s"],
            "search bar": ["ctrl", "l"],
            "address bar": ["ctrl", "l"],
        }
        cleaned_key = re.sub(r"^(?:press|hit|tap|click|kottu)\s+", "", low).strip()
        if cleaned_key in instant_keys:
            pyautogui.hotkey(*instant_keys[cleaned_key])
            return f"Pressed {' + '.join(instant_keys[cleaned_key]).upper()}."

        if low in ("scroll down", "down"):
            pyautogui.scroll(-650)
            return "Scrolled down."
        if low in ("scroll up", "up"):
            pyautogui.scroll(650)
            return "Scrolled up."

        # Bare "type" -> immediately listen for dictation text!
        if low in ("type", "write", "dictate"):
            self.speak("What should I type?")
            dictation = self._listen_utterance(max_seconds=6.0, silence_limit=0.9)
            if dictation:
                payload = re.sub(r"[.]+$", "", dictation.strip())
                if self.last_typed_text and not self.last_typed_text.endswith((" ", "\n")):
                    payload = " " + payload
                pyautogui.write(payload, interval=0.005)
                self.last_typed_text += payload
                return f"Typed {payload.strip()}."
            return "Nothing heard to type."

        if low.startswith(("type ", "write ")):
            parts = t.split(" ", 1)
            if len(parts) > 1 and parts[1].strip():
                payload = re.sub(r"[.]+$", "", parts[1].strip())
                if self.last_typed_text and not self.last_typed_text.endswith((" ", "\n")):
                    payload = " " + payload
                pyautogui.write(payload, interval=0.005)
                self.last_typed_text += payload
                return "Typed."

        if low.startswith("replace ") and " with " in low:
            body = t[8:]
            idx = body.lower().find(" with ")
            old_str = body[:idx].strip()
            new_str = body[idx + 6 :].strip()
            if old_str and old_str in self.last_typed_text:
                updated = self.last_typed_text.replace(old_str, new_str, 1)
                pyautogui.hotkey("ctrl", "a")
                pyautogui.write(updated, interval=0.005)
                self.last_typed_text = updated
                return f"Replaced {old_str} with {new_str}."

        if low.startswith("youtube "):
            q = urllib.parse.quote_plus(t[8:].strip())
            webbrowser.open(f"https://www.youtube.com/results?search_query={q}")
            return "Searching YouTube."
        if low.startswith("spotify "):
            q = urllib.parse.quote_plus(t[8:].strip())
            webbrowser.open(f"https://open.spotify.com/search/{q}")
            return "Searching Spotify."
        if low.startswith("amazon "):
            q = urllib.parse.quote_plus(t[7:].strip())
            webbrowser.open(f"https://www.amazon.in/s?k={q}")
            return "Searching Amazon."

        explicit_screen_queries = (
            "what is on my screen", "what's on my screen", "read this error",
            "read the screen", "describe screen", "describe my screen",
            "explain this screen", "screen lo em undi", "screen chudu",
        )
        if any(p in low for p in explicit_screen_queries):
            return self.vision_qa.describe_screen(t)

        explicit_cam_queries = (
            "in front of camera", "on camera", "what am i holding",
            "look at this", "check webcam", "camera lo em undi", "camera chudu",
        )
        if any(p in low for p in explicit_cam_queries):
            return self.vision_qa.describe_webcam(t)

        if low in ("tailor my resume", "tailor resume for this job"):
            jd = self.browser_agent.read_active_page_text()
            if jd.startswith("Chrome remote debugging"):
                return jd
            return self.workspace_agent.tailor_resume_from_jd(jd)

        if low in ("organize downloads", "clean downloads folder"):
            return self.workspace_agent.organize_downloads()

        if low in ("list tabs", "open tabs", "what tabs are open"):
            return self.browser_agent.list_tabs()

        if low.startswith(("switch to ", "go to tab ")):
            tab_name = re.sub(r"^(?:switch to|go to tab)\s+", "", low).replace("tab", "").strip()
            if tab_name:
                return self.browser_agent.switch_tab(tab_name)

        if low.startswith("close ") and "tab" in low:
            tab_name = low.replace("close", "").replace("this", "").replace("tab", "").strip()
            return self.browser_agent.close_tab(tab_name or None)

        if low in ("summarize this page", "read this page", "ee page summarize chey"):
            page_text = self.browser_agent.read_active_page_text()
            if page_text.startswith("Chrome remote debugging"):
                return page_text
            return self._answer_with_knowledge(f"Summarize this webpage in 3 bullet points:\n{page_text}")

        instant_keys: dict[str, list[str]] = {
            "f11": ["f11"],
            "full screen": ["f11"],
            "fullscreen": ["f11"],
            "escape": ["esc"],
            "esc": ["esc"],
            "enter": ["enter"],
            "close tab": ["ctrl", "w"],
            "ee tab teesey": ["ctrl", "w"],
            "new tab": ["ctrl", "t"],
            "switch tab": ["ctrl", "tab"],
            "close window": ["alt", "f4"],
            "minimize": ["win", "down"],
            "maximize": ["win", "up"],
            "copy": ["ctrl", "c"],
            "paste": ["ctrl", "v"],
            "undo": ["ctrl", "z"],
        }
        cleaned_key = re.sub(r"^(?:press|hit|tap|click|kottu)\s+", "", low).strip()
        if cleaned_key in instant_keys:
            self.screen_agent.press_keys(instant_keys[cleaned_key])
            return f"Pressed {' + '.join(instant_keys[cleaned_key]).upper()}."

        if low in ("scroll down", "down"):
            pyautogui.scroll(-600)
            return "Scrolled down."
        if low in ("scroll up", "up"):
            pyautogui.scroll(600)
            return "Scrolled up."

        if low.startswith(("type ", "write ")):
            payload = t.split(" ", 1)[1].strip()
            if self.last_typed_text and not self.last_typed_text.endswith((" ", "\n")):
                payload = " " + payload
            pyautogui.write(payload, interval=0.01)
            self.last_typed_text += payload
            return "Typed."

        if low.startswith("replace ") and " with " in low:
            body = t[8:]
            idx = body.lower().find(" with ")
            old_str = body[:idx].strip()
            new_str = body[idx + 6 :].strip()
            if old_str and old_str in self.last_typed_text:
                updated = self.last_typed_text.replace(old_str, new_str, 1)
                pyautogui.hotkey("ctrl", "a")
                pyautogui.write(updated, interval=0.005)
                self.last_typed_text = updated
                return f"Replaced {old_str} with {new_str}."

        if low.startswith("youtube "):
            q = urllib.parse.quote_plus(t[8:].strip())
            webbrowser.open(f"https://www.youtube.com/results?search_query={q}")
            return "Opened YouTube."
        if low.startswith("spotify "):
            q = urllib.parse.quote_plus(t[8:].strip())
            webbrowser.open(f"https://open.spotify.com/search/{q}")
            return "Opened Spotify."
        if low.startswith("amazon "):
            q = urllib.parse.quote_plus(t[7:].strip())
            webbrowser.open(f"https://www.amazon.in/s?k={q}")
            return "Opened Amazon."
        if low.startswith(("google ", "search ")):
            q = urllib.parse.quote_plus(t.split(" ", 1)[1].strip())
            webbrowser.open(f"https://www.google.com/search?q={q}")
            return "Searched Google."

        return None

    def _try_screen_automation(self, user_text: str) -> str | None:
        low = user_text.lower().strip()
        action_triggers = (
            "click", "press", "drag", "scroll", "close", "open", "select",
            "alt", "ctrl", "shift", "f1", "f2", "f3", "f4", "f5", "f11", "f12",
            "kottu", "teesey", "nokku", "chey", "button", "tab", "screen", "mouse",
            "shut down", "shutdown", "it", "that",
        )
        if not any(word in low for word in action_triggers):
            return None

        if "shut down" in low or "shutdown" in low:
            os.system("shutdown /s /t 10")
            return "Shutting down Windows in 10 seconds."

        planner_prompt = f"""Convert the desktop command into a JSON execution plan.
Available ops:
- {{"op": "keys", "keys": ["alt", "f4"]}}
- {{"op": "click_text", "target": "Visible Button Name"}}
- {{"op": "drag_text", "from": "Source", "to": "Target"}}
If not a desktop action, return {{"steps": []}}.
Command: "{user_text}"
JSON:"""

        try:
            res = requests.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": CHAT_MODEL,
                    "prompt": planner_prompt,
                    "format": "json",
                    "stream": False,
                    "keep_alive": -1,
                    "options": {"num_ctx": 1024, "num_predict": 100, "temperature": 0.0},
                },
                timeout=12,
            ).json()
            steps = json.loads(res.get("response", "{}")).get("steps", [])
            if steps:
                self._set_hud_state("Executing", f"Running {len(steps)} step(s)...")
                reply = self.screen_agent.run_plan(steps)
                self._set_hud_state("Listening", "Ready — Say 'Chitti'")
                return reply
        except Exception as exc:
            log_boot(f"Automation planner error: {exc}")

        return None

    def _stream_llm_and_speak(self, prompt: str) -> str:
        self._set_hud_state("Thinking", "Thinking...")
        full_reply = ""
        sentence_buf = ""
        try:
            with requests.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": CHAT_MODEL,
                    "prompt": prompt,
                    "stream": True,
                    "keep_alive": -1,
                    "options": {"num_ctx": 1024, "num_predict": 120, "temperature": 0.3},
                },
                stream=True,
                timeout=20,
            ) as resp:
                for raw_line in resp.iter_lines():
                    if not raw_line:
                        continue
                    token = json.loads(raw_line.decode("utf-8")).get("response", "")
                    full_reply += token
                    sentence_buf += token
                    if any(sentence_buf.endswith(p) for p in (". ", "? ", "! ", ".\n", "?\n", "!\n")):
                        chunk = sentence_buf.strip()
                        sentence_buf = ""
                        if chunk:
                            self.speak(chunk)
            if sentence_buf.strip():
                self.speak(sentence_buf.strip())
        except Exception as exc:
            err = f"Local LLM error: {exc}"
            self.speak(err)
            return err
        finally:
            self._set_hud_state("Listening", "Ready — Say 'Chitti'")
        return full_reply.strip()

    def _answer_with_knowledge(self, user_text: str, stream_speech: bool = False) -> str:
        low = user_text.lower().strip()

        if low.startswith(("remember that ", "save note ", "note this ")):
            note_body = user_text.split(" ", 2)[-1].strip()
            if note_body:
                reply = self.rag_engine.add_note("Voice Note", note_body)
                if stream_speech:
                    self.speak(reply)
                return reply

        if self._rag_engine is not None or any(w in low for w in ("my note", "my resume", "what did i save", "remembered")):
            rag_reply = self.rag_engine.answer_query(user_text)
            if rag_reply:
                if stream_speech:
                    self.speak(rag_reply)
                return rag_reply

        if self.knowledge_engine is not None and hasattr(self.knowledge_engine, "answer"):
            try:
                ke_reply = self.knowledge_engine.answer(user_text)
                if ke_reply:
                    reply = str(ke_reply)
                    if stream_speech:
                        self.speak(reply)
                    return reply
            except Exception:
                pass

        prompt = (
            "You are CHITTI, a fast offline desktop AI assistant. "
            "Answer concisely in 1-2 short sentences.\n\n"
            f"RECENT CONVERSATION:\n{self._format_history()}\n\n"
            f"USER: {user_text}\nCHITTI:"
        )
        if stream_speech:
            return self._stream_llm_and_speak(prompt)

        try:
            res = requests.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": CHAT_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "keep_alive": -1,
                    "options": {"num_ctx": 1024, "num_predict": 120, "temperature": 0.3},
                },
                timeout=15,
            ).json()
            return str(res.get("response", "")).strip() or "I did not get a response."
        except Exception as exc:
            return f"Local LLM error: {exc}"

    def process_command(self, transcript: str, speak_streamed: bool = False) -> str:
        text = transcript.strip()
        if not text:
            return ""
        t_cmd = time.perf_counter()
        log_boot(f"[USER]: {text}")


        direct_reply = self._try_instant_fastpath(text) or self._try_screen_automation(text)
        if direct_reply is not None:
            elapsed_ms = (time.perf_counter() - t_cmd) * 1000
            log_boot(f"[DONE in {elapsed_ms:.1f} ms]: {direct_reply}")
            self.chat_history.append({"role": "user", "content": text})
            self.chat_history.append({"role": "assistant", "content": direct_reply})
            if speak_streamed:
                self.speak(direct_reply)
                return ""
            return direct_reply

        llm_reply = self._answer_with_knowledge(text, stream_speech=speak_streamed)
        self.chat_history.append({"role": "user", "content": text})
        self.chat_history.append({"role": "assistant", "content": llm_reply})
        return "" if speak_streamed else llm_reply

    def _listen_utterance(self, max_seconds: float = 5.0, silence_limit: float = 0.85) -> str:
        sample_rate = 16000
        block_sec = 0.08
        block_size = int(sample_rate * block_sec)
        speech_threshold = 0.0025

        frames: list[np.ndarray] = []
        started = False
        silent_time = 0.0
        elapsed = 0.0

        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=block_size,
            device=MIC_DEVICE_INDEX,
        ) as stream:
            while elapsed < max_seconds:
                chunk, _ = stream.read(block_size)
                flat = chunk.flatten()
                rms = float(np.sqrt(np.mean(flat ** 2)))
                elapsed += block_sec

                if rms >= speech_threshold:
                    if not started:
                        print("  [Mic active - hearing voice...]", flush=True)
                    started = True
                    silent_time = 0.0
                    frames.append(flat)
                elif started:
                    frames.append(flat)
                    silent_time += block_sec
                    if silent_time >= silence_limit:
                        break

        if not frames:
            return ""

        audio = np.concatenate(frames)
        segments, _ = self.whisper.transcribe(
            audio,
            language="en",
            beam_size=1,
            vad_filter=True,
            initial_prompt="Chitti, open YouTube, search Veera Veera on YouTube, open WhatsApp, press F11, what is on my screen.",
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        if text:
            log_boot(f"[HEARD]: {text}")
        return text

    def run_forever(self) -> None:
        self._set_hud_state("Listening", "Ready — Say 'Chitti'")
        self.speak("Chitti online.")
        wake_aliases = ("chitti", "chitty", "cheetah", "city", "kitty")
        while True:
            is_followup = time.time() < self.active_until
            heard = self._listen_utterance(max_seconds=5.0, silence_limit=0.85)
            if not heard:
                continue
            low = heard.lower().strip()
            matched_alias = next((w for w in wake_aliases if w in low), None)
            if matched_alias:
                after_wake = re.split(matched_alias, low, maxsplit=1)[-1].strip(" ,.!?")
                if len(after_wake.split()) >= 2:
                    self.process_command(after_wake, speak_streamed=True)
                else:
                    self.active_until = time.time() + 8.0
                    self.speak("Yes?")
                    cmd = self._listen_utterance(max_seconds=5.5, silence_limit=0.85)
                    if cmd:
                        self.process_command(cmd, speak_streamed=True)
            elif is_followup and len(low.strip(" ,.!?")) >= 2:
                # Follow-up command within 8s window—no need to repeat 'Chitti'!
                self.process_command(heard, speak_streamed=True)


if __name__ == "__main__":
    try:
        assistant = ChittiVoiceAssistant()
        assistant.run_forever()
    except Exception as fatal_exc:
        log_boot(f"FATAL CRASH: {fatal_exc}")
        raise
