import urllib.request
import os
import re
import sys
import json
import time
import wave
import ctypes
from ctypes import wintypes
import asyncio
import datetime
import tempfile
import threading
import subprocess
import urllib.parse
import webbrowser
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from collections import deque

# 1. Hard Windows Single-Instance Lock
_MUTEX = ctypes.windll.kernel32.CreateMutexW(None, False, "Global\\CHITTI_JARVIS_SINGLE_INSTANCE_V2")
if ctypes.windll.kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
    sys.exit(0)

import numpy as np
import sounddevice as sd
import pyautogui
import pyperclip
import requests
import pygame
import edge_tts

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.audio.transcriber import warmup_transcriber, transcribe_audio
from src.executor.screen_actor import ChittiScreenActor
from src.vision.head_cursor import ChittiGestureController
from src.vision.camera_analyst import ChittiMultimodalAnalyst
from src.ui.hud_overlay import ChittiJarvisHUD
from src.ai.knowledge_engine import ChittiKnowledgeEngine

LOG_FILE = ROOT_DIR / "chitti.log"
_log_formatter = logging.Formatter(
    fmt="[%(asctime)s] [CHITTI] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

_file_handler = RotatingFileHandler(
    LOG_FILE,
    maxBytes=2 * 1024 * 1024,
    backupCount=2,
    encoding="utf-8",
)
_file_handler.setFormatter(_log_formatter)

_stream_handler = logging.StreamHandler()
_stream_handler.setFormatter(_log_formatter)

logging.basicConfig(
    level=logging.INFO,
    handlers=[_file_handler, _stream_handler],
    force=True,
)
logger = logging.getLogger("ChittiJarvisCore")

SAMPLE_RATE = 16000
BLOCK_DURATION = 0.05
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_DURATION)

# Original clean, reliable voice thresholds
RMS_SPEECH_THRESHOLD = 380.0
INTERRUPT_RMS_THRESHOLD = 950.0
INTERRUPT_GRACE_SEC = 0.30
INTERRUPT_CONFIRM_FRAMES = 3

SILENCE_TIMEOUT_SEC = 0.65
MAX_UTTERANCE_SEC = 22.0
ACTIVE_CONVERSATION_WINDOW_SEC = 25.0
STREAM_IDLE_RECYCLE_SEC = 18.0  # Prevents Realtek mic sleep freeze during silence

WEB_SHORTCUTS = {
    "amazon": "https://www.amazon.in",
    "flipkart": "https://www.flipkart.com",
    "gemini": "https://gemini.google.com",
    "youtube": "https://www.youtube.com",
    "github": "https://github.com",
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "chatgpt": "https://chatgpt.com",
    "whatsapp": "https://web.whatsapp.com",
    "netflix": "https://www.netflix.com",
    "linkedin": "https://www.linkedin.com",
    "leetcode": "https://leetcode.com",
    "hackerrank": "https://www.hackerrank.com",
    "geeksforgeeks": "https://www.geeksforgeeks.org",
    "stackoverflow": "https://stackoverflow.com",
    "stack overflow": "https://stackoverflow.com",
    "canva": "https://www.canva.com",
    "instagram": "https://www.instagram.com",
    "twitter": "https://x.com",
    "x.com": "https://x.com",
}

APP_SHORTCUTS = {
    "whatsapp": "shell:AppsFolder\\5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App",
    "whats app": "shell:AppsFolder\\5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App",
    "spotify": "shell:AppsFolder\\SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify",
    "telegram": "tg:",
    "discord": "discord:",
    "steam": "steam:",
    "camera": "microsoft.windows.camera:",
    "task manager": "taskmgr",
    "calculator": "calc",
    "notepad": "notepad",
    "chrome": "chrome",
    "browser": "msedge",
    "edge": "msedge",
    "vs code": "code",
    "vscode": "code",
    "explorer": "explorer",
    "file explorer": "explorer",
    "terminal": "wt",
    "powershell": "powershell",
    "settings": "ms-settings:",
}


class ChittiJarvisAgent:
    def __init__(self):
        logger.info("Booting CHITTI JARVIS OS Agent...")
        pygame.mixer.init()

        self.actor = ChittiScreenActor()
        self.gesture_ctrl = ChittiGestureController(on_close_app=self.actor.close_active_app)
        self.vision_analyst = ChittiMultimodalAnalyst()

        self.ollama_base = "http://127.0.0.1:11434"
        self.ollama_url = f"{self.ollama_base}/api/chat"
        self.llm_model = "qwen3:4b-instruct"
        self.tts_voice = "en-IN-NeerjaNeural"

        self.running = True
        self.force_wake = False
        self.active_until = 0.0
        self.is_speaking = False
        self.speech_started_at = 0.0

        self.chat_history: list[dict] = []
        self._tts_lock = threading.Lock()
        self._tts_proc = None

        self.notes_dir = ROOT_DIR / "notes"
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        self.notes_file = self.notes_dir / "study_notes.md"
        self.knowledge_dir = ROOT_DIR / "knowledge"
        self.knowledge = ChittiKnowledgeEngine(str(self.knowledge_dir))

        self.hud = ChittiJarvisHUD(
            on_wake_toggle=self.trigger_manual_wake,
            on_cursor_toggle=self.toggle_cursor_from_tray,
            on_quit=self.shutdown,
        )

    def _ensure_ollama_running(self) -> bool:
        """Checks if Ollama is reachable; auto-starts 'ollama serve' if stopped."""
        try:
            r = requests.get(f"{self.ollama_base}/api/tags", timeout=1.5)
            if r.status_code == 200:
                return True
        except Exception:
            pass

        logger.warning("Ollama unreachable â€” starting 'ollama serve' automatically...")
        try:
            subprocess.Popen(
                ["ollama", "serve"],
                creationflags=subprocess.CREATE_NO_WINDOW,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            for _ in range(12):
                time.sleep(0.8)
                try:
                    if requests.get(f"{self.ollama_base}/api/tags", timeout=1.5).status_code == 200:
                        logger.info("Ollama server recovered and online.")
                        return True
                except Exception:
                    continue
        except Exception as e:
            logger.error(f"Failed to launch ollama serve: {e}")
        return False

    def trigger_manual_wake(self) -> None:
        """Triggered by Ctrl+Shift, Ctrl+Space, Ctrl+Alt+C, or System Tray."""
        logger.info("Manual wake/interrupt triggered.")
        self.stop_speaking()
        self.force_wake = True
        self.active_until = time.time() + ACTIVE_CONVERSATION_WINDOW_SEC
        self.hud.update_status("LISTENING", "Listening now â€” speak your question...")

    def toggle_cursor_from_tray(self) -> None:
        if self.gesture_ctrl.running:
            self.gesture_ctrl.stop()
            logger.info("Fingertip cursor disabled via tray.")
            self.hud.update_status("STANDBY", "")
        else:
            self.gesture_ctrl.start()
            logger.info("Fingertip cursor enabled via tray.")
            self.hud.update_status("CURSOR", "Fingertip cursor active")

    def stop_speaking(self) -> None:
        self.is_speaking = False
        try:
            if pygame.mixer.music.get_busy():
                pygame.mixer.music.stop()
        except Exception:
            pass
        if self._tts_proc and self._tts_proc.poll() is None:
            self._tts_proc.terminate()

    def _speak_worker(self, text: str) -> None:
        with self._tts_lock:
            self.is_speaking = True
            self.speech_started_at = time.time()
            tmp_mp3 = None
            try:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
                tmp_mp3 = tmp.name
                tmp.close()

                async def _synthesize():
                    comm = edge_tts.Communicate(text, self.tts_voice, rate="+6%")
                    await comm.save(tmp_mp3)

                if not self.is_speaking:
                    return

                asyncio.run(_synthesize())
                if not self.is_speaking:
                    return

                self.speech_started_at = time.time()
                pygame.mixer.music.load(tmp_mp3)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy() and self.running and self.is_speaking:
                    if (time.time() - self.speech_started_at) > 45.0:
                        break
                    time.sleep(0.03)
                pygame.mixer.music.stop()
                pygame.mixer.music.unload()
            except Exception as e:
                logger.warning(f"Neural TTS fallback to SAPI ({e})")
                if not self.is_speaking:
                    return
                ascii_safe = text.encode("ascii", errors="ignore").decode("ascii").strip() or "Done."
                safe_text = ascii_safe.replace("'", " ").replace('"', " ").replace("\n", " ")[:550]
                ps_cmd = (
                    "Add-Type -AssemblyName System.Speech; "
                    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    "$s.Rate = 1; "
                    f"$s.Speak('{safe_text}');"
                )
                self.speech_started_at = time.time()
                self._tts_proc = subprocess.Popen(
                    ["powershell", "-NoProfile", "-Command", ps_cmd],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                while self._tts_proc.poll() is None and self.is_speaking and self.running:
                    if (time.time() - self.speech_started_at) > 45.0:
                        break
                    time.sleep(0.03)
                if self._tts_proc.poll() is None:
                    self._tts_proc.terminate()
            finally:
                self.is_speaking = False
                if tmp_mp3 and os.path.exists(tmp_mp3):
                    try:
                        os.remove(tmp_mp3)
                    except Exception:
                        pass

    def speak(self, text: str, question: str = "", show_panel: bool = False) -> None:
        if not text:
            return
        logger.info(f"[REPLY] {text}")
        full_text = text if (show_panel or len(text) > 130) else ""
        self.hud.update_status("SPEAKING", text, full_answer=full_text, user_question=question)
        self.stop_speaking()
        self.is_speaking = True
        self.speech_started_at = time.time()
        threading.Thread(target=self._speak_worker, args=(text,), daemon=True).start()

    def _save_wav(self, audio_frames: list[np.ndarray]) -> str:
        pcm_data = np.concatenate(audio_frames, axis=0)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        tmp_path = tmp.name
        tmp.close()
        with wave.open(tmp_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm_data.tobytes())
        return tmp_path

    def listen_naturally(self) -> str:
        pre_roll = deque(maxlen=int(0.9 / BLOCK_DURATION))
        recorded_frames = []
        speaking = False
        last_voice_time = 0.0
        speech_start_time = 0.0
        interrupt_streak = 0
        stream_opened_at = time.time()

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=BLOCK_SIZE) as stream:
            while self.running:
                now = time.time()

                # Recycle idle mic stream every 18s in STANDBY so Realtek audio never suspends
                if (
                    not speaking
                    and not self.force_wake
                    and now >= self.active_until
                    and (now - stream_opened_at) >= STREAM_IDLE_RECYCLE_SEC
                ):
                    return ""

                data, _ = stream.read(BLOCK_SIZE)
                chunk = data.copy()
                rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))

                # Safety guard so stale TTS flags can never raise the threshold permanently
                if self.is_speaking and (now - self.speech_started_at) > 45.0:
                    self.is_speaking = False

                tts_active = self.is_speaking or pygame.mixer.music.get_busy()

                if not speaking:
                    pre_roll.append(chunk)

                    if tts_active:
                        if (now - self.speech_started_at) < INTERRUPT_GRACE_SEC:
                            interrupt_streak = 0
                            continue

                        if rms >= INTERRUPT_RMS_THRESHOLD:
                            interrupt_streak += 1
                            if interrupt_streak >= INTERRUPT_CONFIRM_FRAMES:
                                logger.info(f"Voice interrupt triggered (RMS={rms:.0f}) â€” capturing new question.")
                                self.stop_speaking()
                                self.force_wake = True
                                self.active_until = now + ACTIVE_CONVERSATION_WINDOW_SEC
                                speaking = True
                                speech_start_time = now
                                last_voice_time = now
                                recorded_frames.extend(pre_roll)
                                recorded_frames.append(chunk)
                                self.hud.update_status("LISTENING", "Listening to your new question...")
                        else:
                            interrupt_streak = 0
                    else:
                        interrupt_streak = 0
                        if rms >= RMS_SPEECH_THRESHOLD:
                            speaking = True
                            speech_start_time = now
                            last_voice_time = now
                            recorded_frames.extend(pre_roll)
                            recorded_frames.append(chunk)
                            if now < self.active_until or self.force_wake:
                                self.hud.update_status("LISTENING", "Listening...")
                else:
                    recorded_frames.append(chunk)
                    if rms >= RMS_SPEECH_THRESHOLD:
                        last_voice_time = now
                    if (now - last_voice_time) >= SILENCE_TIMEOUT_SEC or (now - speech_start_time) >= MAX_UTTERANCE_SEC:
                        break

        if not self.running or not recorded_frames:
            return ""

        wav_path = self._save_wav(recorded_frames)
        try:
            return transcribe_audio(wav_path, model_size="small")
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)

    def _reliable_type(self, text: str, press_enter: bool = False) -> str:
        if not text:
            return "Nothing to type."
        try:
            pyperclip.copy(text)
            time.sleep(0.15)
            pyautogui.hotkey("ctrl", "v")
            time.sleep(0.15)
            if press_enter:
                pyautogui.press("enter")
            return f"Typed '{text}'" + (" and pressed Enter." if press_enter else ".")
        except Exception as e:
            logger.error(f"Type failed: {e}")
            pyautogui.write(text, interval=0.02)
            if press_enter:
                pyautogui.press("enter")
            return f"Typed '{text}'."

    def _reliable_search(self, query: str) -> str:
        if not query:
            return "No search query given."
        pyautogui.hotkey("ctrl", "k")
        time.sleep(0.25)
        return self._reliable_type(query, press_enter=True)

    def _open_target(self, target: str) -> str:
        t = target.strip().lower().rstrip(".")
        cleaned = re.sub(r"\b(in browser|in chrome|in edge|website|site|app)\b", "", t).strip()
        if not cleaned:
            cleaned = t

        for key, app_cmd in APP_SHORTCUTS.items():
            if key == cleaned or key in cleaned:
                try:
                    if app_cmd.startswith("shell:"):
                        subprocess.Popen(["explorer.exe", app_cmd])
                    else:
                        os.startfile(app_cmd)
                    return f"Opened {key.title()}."
                except Exception:
                    if app_cmd == "chrome":
                        os.startfile("msedge")
                        return "Chrome was not found, so I opened Microsoft Edge."
                    if key in WEB_SHORTCUTS:
                        webbrowser.open(WEB_SHORTCUTS[key])
                        return f"Opened {key.title()} in browser."

        for key, url in WEB_SHORTCUTS.items():
            if key in cleaned or key in t:
                webbrowser.open(url)
                return f"Opened {key.title()}."

        if "." in cleaned and " " not in cleaned:
            url = cleaned if cleaned.startswith("http") else f"https://{cleaned}"
            webbrowser.open(url)
            return f"Opened {cleaned}."

        if len(cleaned) >= 3:
            webbrowser.open(f"https://www.google.com/search?q={urllib.parse.quote(cleaned)}")
            return f"Searched the browser for {cleaned}."

        return "Please repeat the website or app name."

    def _save_screen_note(self, user_prompt: str) -> str:
        summary = self.vision_analyst.summarize_screen(
            "Extract the key topic, formulas, code, or bullet points from this screen clearly."
        )
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        entry = f"\n## Note â€” {timestamp}\n**Prompt:** {user_prompt}\n\n{summary}\n\n---\n"
        with open(self.notes_file, "a", encoding="utf-8") as f:
            f.write(entry)
        return f"Saved a study note to notes/study_notes.md.\n\n{summary}"

    def _generate_and_paste_code(self, request_text: str) -> str:
        self._ensure_ollama_running()
        resp = requests.post(
            self.ollama_url,
            json={
                "model": self.llm_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "/no_think\nOutput ONLY clean, runnable source code with no markdown fences and no explanation.",
                    },
                    {"role": "user", "content": request_text},
                ],
                "stream": False,
                "think": False,
                "keep_alive": -1,
                "options": {"temperature": 0.1, "num_ctx": 2048, "num_batch": 512, "num_predict": 180},
            },
            timeout=30,
        )
        resp.raise_for_status()
        code = resp.json().get("message", {}).get("content", "").strip()
        code = re.sub(r"<think>.*?</think>", "", code, flags=re.DOTALL).strip()
        code = re.sub(r"^```[a-zA-Z0-9+#]*\n?", "", code)
        code = re.sub(r"\n?```$", "", code).strip()
        if not code:
            return "Could not generate code for that request."
        self._reliable_type(code, press_enter=False)
        return f"Generated and pasted into your active editor:\n\n{code}"


    def _warmup_llm(self) -> None:
        """Pre-loads qwen3:4b-instruct into GPU VRAM at startup so first command is instant."""
        try:
            requests.post(
                self.ollama_url,
                json={
                    "model": self.llm_model,
                    "messages": [{"role": "user", "content": "/no_think hi"}],
                    "stream": False,
                    "think": False,
                    "keep_alive": -1,
                    "options": {"num_ctx": 2048, "num_predict": 4},
                },
                timeout=20,
            )
            logger.info("Ollama LLM pre-warmed in GPU VRAM.")
        except Exception as e:
            logger.warning(f"LLM warmup skipped: {e}")

    def _answer_with_knowledge(self, utterance: str) -> str:
        """Combines personal notes (notes/ + knowledge/) + live web search into a structured answer."""
        notes_ctx = self.knowledge.search_local_notes(utterance, max_chunks=2)
        extra_notes = ""
        if self.notes_file.exists():
            try:
                raw_n = self.notes_file.read_text(encoding="utf-8", errors="ignore")
                words = [w for w in utterance.lower().split() if len(w) > 3]
                hits = [p.strip() for p in raw_n.split("\n\n") if any(w in p.lower() for w in words)]
                if hits:
                    extra_notes = "\n".join(hits[:2])[:500]
            except Exception:
                pass

        web_ctx = self.knowledge.search_web(utterance, max_results=4)
        context_blocks = [b for b in [notes_ctx, extra_notes, web_ctx] if b]
        context_str = "\n\n".join(context_blocks)

        sys_prompt = (
            "/no_think\n"
            "You are CHITTI, a fast, structured AI assistant for a Computer Science engineering student.\n"
            "Rules:\n"
            "- Start with a direct 1-sentence answer.\n"
            "- Follow with 3 to 4 crisp bullet points (- ) covering key facts, steps, or examples.\n"
            "- Keep total response under 110 words so it speaks fast and reads cleanly in the side panel.\n"
            "- Use the provided LIVE WEB & NOTES CONTEXT when relevant."
        )
        user_msg = f"QUESTION: {utterance}\n\nCONTEXT:\n{context_str}" if context_str else utterance

        messages = [{"role": "system", "content": sys_prompt}]
        messages.extend(self.chat_history[-4:])
        messages.append({"role": "user", "content": user_msg})

        resp = requests.post(
            self.ollama_url,
            json={
                "model": self.llm_model,
                "messages": messages,
                "stream": False,
                "think": False,
                "keep_alive": -1,
                "options": {"temperature": 0.2, "num_ctx": 2048, "num_batch": 512, "num_predict": 220},
            },
            timeout=25,
        )
        resp.raise_for_status()
        ans = resp.json().get("message", {}).get("content", "").strip()
        ans = re.sub(r"<think>.*?</think>", "", ans, flags=re.DOTALL).strip()
        return ans or "I could not find a clear answer for that."

    def _try_instant_fastpath(self, utterance: str, low: str) -> bool:
        """Executes common commands in <50ms without waiting on the LLM."""
        # Instant scroll
        if low in {"scroll down", "down"}:
            pyautogui.scroll(-650)
            return True
        if low in {"scroll up", "up"}:
            pyautogui.scroll(650)
            return True
        if low == "scroll left":
            pyautogui.hscroll(-650)
            return True
        if low == "scroll right":
            pyautogui.hscroll(650)
            return True

        # Instant natural English text editing & continuation typing (<30ms)
        if any(p in low for p in [
            "remove this text", "clear this text", "delete this text",
            "clear everything", "delete everything", "erase everything",
            "clear all", "delete all", "erase all", "clear the box", "clear box",
            "remove all text", "wipe this"
        ]):
            pyautogui.hotkey("ctrl", "a")
            time.sleep(0.03)
            pyautogui.press("backspace")
            return True

        if any(p in low for p in [
            "delete this line", "remove this line", "clear this line", "erase this line"
        ]):
            pyautogui.press("home")
            time.sleep(0.02)
            pyautogui.hotkey("shift", "end")
            time.sleep(0.02)
            pyautogui.press("backspace")
            return True

        m_del_words = re.match(r"^(?:delete|remove|erase)\s+(?:the\s+)?last\s+(\d+)\s+words?$", low)
        if m_del_words:
            count = min(int(m_del_words.group(1)), 30)
            for _ in range(count):
                pyautogui.hotkey("ctrl", "backspace")
                time.sleep(0.015)
            return True

        if low in {
            "delete that", "remove that", "erase that", "backspace that",
            "delete last word", "remove last word", "delete the last word",
            "remove the last word", "delete previous word", "undo typing"
        }:
            pyautogui.hotkey("ctrl", "backspace")
            return True

        m_replace = re.match(r"^(?:replace|change)\s+(?:this|this text|everything|all)\s+(?:with|to)\s+(.+)$", utterance, flags=re.IGNORECASE)
        if m_replace:
            new_txt = m_replace.group(1).strip()
            pyautogui.hotkey("ctrl", "a")
            time.sleep(0.03)
            pyautogui.press("backspace")
            time.sleep(0.03)
            self._reliable_type(new_txt, press_enter=False)
            return True

        m_cont = re.match(r"^(?:now\s+)?(?:type|write|add|append|continue with)\s+(.+)$", utterance, flags=re.IGNORECASE)
        if m_cont and not any(k in low for k in ["code", "program", "script", "function", "in python", "in c++", "in java"]):
            self._reliable_type(m_cont.group(1).strip(), press_enter=False)
            return True

        # Instant keyboard shortcuts
        quick_keys = {
            "copy": ["ctrl", "c"],
            "copy that": ["ctrl", "c"],
            "paste": ["ctrl", "v"],
            "paste it": ["ctrl", "v"],
            "save": ["ctrl", "s"],
            "save file": ["ctrl", "s"],
            "undo": ["ctrl", "z"],
            "select all": ["ctrl", "a"],
            "press enter": ["enter"],
            "enter": ["enter"],
            "close window": ["alt", "f4"],
            "close app": ["alt", "f4"],
        }
        if low in quick_keys:
            self.actor.press_keys(quick_keys[low])
            return True

        # Instant YouTube play / search
        m_yt = re.match(r"^(?:play|search)\s+(.+?)\s+(?:on|in)\s+youtube$", low)
        if m_yt:
            q = m_yt.group(1).strip()
            self.speak(f"Playing {q} on YouTube.")
            search_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(q)}"
            try:
                req = urllib.request.Request(search_url, headers={"User-Agent": "Mozilla/5.0"})
                html = urllib.request.urlopen(req, timeout=3).read().decode("utf-8", errors="ignore")
                vids = re.findall(r'"videoId":"([a-zA-Z0-9_-]{11})"', html)
                if vids:
                    webbrowser.open(f"https://www.youtube.com/watch?v={vids[0]}")
                    return True
            except Exception:
                pass
            webbrowser.open(search_url)
            return True

        # Instant Spotify play
        m_sp = re.match(r"^play\s+(.+?)\s+(?:on|in)\s+spotify$", low)
        if m_sp:
            q = m_sp.group(1).strip()
            self.speak(f"Playing {q} on Spotify.")
            os.startfile(f"spotify:search:{urllib.parse.quote(q)}")
            time.sleep(3.0)
            for _ in range(3):
                pyautogui.press("tab")
                time.sleep(0.12)
            pyautogui.press("enter")
            time.sleep(0.7)
            pyautogui.press("space")
            return True

        # Instant Google / Amazon search
        m_gg = re.match(r"^(?:search\s+google\s+for|google\s+search|google)\s+(.+)$", low)
        if m_gg:
            q = m_gg.group(1).strip()
            webbrowser.open(f"https://www.google.com/search?q={urllib.parse.quote(q)}")
            self.speak(f"Searched Google for {q}.")
            return True

        m_amz = re.match(r"^(?:search\s+amazon\s+for|amazon)\s+(.+)$", low)
        if m_amz:
            q = m_amz.group(1).strip()
            webbrowser.open(f"https://www.amazon.in/s?k={urllib.parse.quote(q)}")
            self.speak(f"Searched Amazon for {q}.")
            return True

        return False

    def _check_wake_gate(self, raw_speech: str) -> tuple[bool, str]:
        """Allows instant activation on 'CHITTI' wake word, hotkeys, or active 25s window."""
        now = time.time()
        wake_match = re.match(
            r"^\s*(hey\s+|hi\s+|era\s+|orey\s+)?(chitti|chitty|city)\b", raw_speech, flags=re.IGNORECASE
        )

        if wake_match or self.force_wake or now < self.active_until:
            self.force_wake = False
            self.active_until = now + ACTIVE_CONVERSATION_WINDOW_SEC
            utterance = re.sub(
                r"^(hey\s+|hi\s+|era\s+|orey\s+)?(chitti|chitty|city)[\s,!.?]*", "", raw_speech, flags=re.IGNORECASE
            ).strip()
            return True, utterance

        logger.info(f"[STANDBY ignored]: {raw_speech}")
        return False, ""

    def understand_and_act(self, user_speech: str) -> bool:
        clean = user_speech.strip()
        if not clean:
            return True

        awake, utterance = self._check_wake_gate(clean)
        if not awake:
            return True

        logger.info(f"[YOU] {clean}")
        self.stop_speaking()

        if not utterance:
            self.speak("Yes, I am here. How can I help?")
            return True

        low = utterance.lower().strip(".,!? ")

        # Instant stop command if user just says "stop" while interrupting
        if low in {"stop", "stop talking", "quiet", "silence", "wait"}:
            self.active_until = time.time() + ACTIVE_CONVERSATION_WINDOW_SEC
            self.hud.update_status("LISTENING", "Stopped â€” ask your next question...")
            return True

        # Sleep / Hide HUD & Side Panel command
        if any(w in low for w in ["stop listening", "go to sleep", "standby", "sleep mode", "hide"]):
            self.active_until = 0.0
            self.force_wake = False
            logger.info("Entered STANDBY mode (HUD and side panel hidden).")
            self.hud.hide_side_panel()
            self.hud.update_status("STANDBY", "")
            return True

        if any(w in low for w in ["close panel", "hide panel", "close side"]):
            self.hud.hide_side_panel()
            return True

        self.hud.update_status("THINKING", f"You: {utterance}")

        # 1. Explicit Camera/Finger Cursor check FIRST
        if any(w in low for w in ["cursor", "finger mouse", "hand mouse"]):
            if any(off in low for off in ["off", "stop", "close", "disable"]):
                self.speak(self.gesture_ctrl.stop())
            else:
                self.speak(self.gesture_ctrl.start())
            return True

        # 2. Camera Object / Notebook Q&A
        if any(w in low for w in ["camera", "webcam", "showing you"]):
            self.speak("Looking through the camera now...")
            img_b64 = self.gesture_ctrl.capture_snapshot_b64()
            reply = self.vision_analyst.analyze_camera_view(
                img_b64, utterance, open_research=("search" in low or "google" in low)
            )
            self.speak(reply, question=utterance, show_panel=True)
            self._remember(utterance, reply)
            return True

        # 3. Study Note-Taker
        if any(w in low for w in ["save note", "save a note", "take note"]):
            self.speak("Reading your screen and saving a study note...")
            reply = self._save_screen_note(utterance)
            self.speak(reply, question=utterance, show_panel=True)
            self._remember(utterance, reply)
            return True

        # 4. Screen Q&A & Summarization
        if any(w in low for w in ["screen", "explain this", "summarize", "error on"]):
            self.speak("Checking your screen now...")
            reply = self.vision_analyst.summarize_screen(utterance)
            self.speak(reply, question=utterance, show_panel=True)
            self._remember(utterance, reply)
            return True

        # 4.5 Fast-path instant app/website opener (0ms LLM delay)
        if low.startswith("open ") and " and " not in low and " search " not in low:
            target_name = low[5:].strip()
            if target_name:
                self.speak(self._open_target(target_name))
                return True

        # 4.6 Fast-path instant shortcuts, scroll, YouTube, Spotify, Google/Amazon (0ms LLM delay)
        if self._try_instant_fastpath(utterance, low):
            return True

        # 5. Macro workflow modes
        if "coding mode" in low:
            self._open_target("vs code")
            cursor_msg = self.gesture_ctrl.start()
            self.speak(f"Coding mode activated. VS Code opened and {cursor_msg}")
            return True

        if "study mode" in low:
            self._open_target("gemini")
            self.speak("Study mode ready. Ask me any doubt about your screen or notes anytime.")
            return True

        # 6. Full natural language English LLM router
        system_prompt = (
            "/no_think\n"
            "You are CHITTI, a friendly, intelligent Windows laptop AI assistant like JARVIS.\n"
            "The user speaks in English or Telugu (including Computer Science terms like DSA, COA, OS, DBMS, Python, C++).\n"
            "Understand their true intent and output ONLY ONE valid JSON object:\n"
            '1. {"action": "exit"} -> User explicitly says quit chitti, exit program, or shut down chitti.\n'
            '2. {"action": "finger_cursor_on"} -> User wants to turn on hand/finger cursor or control mouse with hand.\n'
            '3. {"action": "finger_cursor_off"} -> User wants to turn off hand/finger cursor.\n'
            '4. {"action": "camera_look", "research": false} -> User is holding an object, phone, book, or note in front of the webcam.\n'
            '5. {"action": "screen_look"} -> User asks about what is currently on their laptop screen.\n'
            '6. {"action": "save_note"} -> User wants to save a study note from the screen.\n'
            '7. {"action": "write_code", "spec": "<coding prompt>"} -> User asks you to write/generate code (e.g., "Write binary search in C++").\n'
            '8. {"action": "open_and_search", "site": "<youtube|google|amazon|flipkart|github>", "query": "<exact search text>"} -> User asks to open a site AND search.\n'
            '8b. {"action": "whatsapp_send", "contact": "<person name>", "message": "<exact message text>", "send_now": false} -> User asks to open WhatsApp and type/send a message to a contact.\n'
            '8c. {"action": "spotify_play", "query": "<song and movie/artist name>"} -> User asks to play a song, track, album, or artist on Spotify.\n'
            '8d. {"action": "youtube_play", "query": "<video, song, or topic name>"} -> User asks to open YouTube and play a video or song.\n'
            '9. {"action": "multi_step_task", "goal": "<clear English instruction>"} -> Complex UI task like "Add first product to cart" or "Fix spelling mistake".\n'
            '10. {"action": "type_text", "text": "<exact text to type>", "press_enter": false} -> User asks to type or continue typing words where the cursor is.\n'
            '10b. {"action": "edit_text", "mode": "clear_all|clear_line|delete_word|replace_all", "text": "<replacement text if replace_all>"} -> User naturally asks to remove, clear, erase, or replace typed text.\n'
            '11. {"action": "key_combo", "keys": ["enter"]} -> User asks to press a key or shortcut ("press enter" -> ["enter"], "control c" -> ["ctrl", "c"], "control v" -> ["ctrl", "v"], "backspace" -> ["backspace"], "alt f4" -> ["alt", "f4"], "save" -> ["ctrl", "s"]).\n'
            '12. {"action": "search_box", "query": "<search query>"} -> User wants to search inside the currently open window.\n'
            '13. {"action": "fill_form"} -> User asks to auto-fill a form with their saved profile details.\n'
            '14. {"action": "open_app", "target": "<app or website name>"} -> User wants to open an app or website (if they say "Open LinkedIn in browser" or "Open LeetCode in browser", target MUST be "linkedin" or "leetcode", NOT "chrome").\n'
            '15. {"action": "scroll", "direction": "up|down|left|right"} -> User wants to scroll.\n'
            '16. {"action": "talk", "reply": "<clear, well-structured answer; use bullet points for explanations/concepts so it reads cleanly in the side panel>"}\n\n'
            "Output ONLY valid JSON."
        )

        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(self.chat_history[-6:])
        messages.append({"role": "user", "content": utterance})

        try:
            self._ensure_ollama_running()
            resp = requests.post(
                self.ollama_url,
                json={
                    "model": self.llm_model,
                    "messages": messages,
                    "stream": False,
                    "think": False,
                    "keep_alive": -1,
                    "options": {"temperature": 0.1, "num_predict": 260},
                },
                timeout=30,
            )
            resp.raise_for_status()
            raw = resp.json().get("message", {}).get("content", "").strip()
            raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if not m:
                self.speak(raw or "I didn't catch that. Could you repeat it?", question=utterance)
                return True

            data = json.loads(m.group(0))
            act = data.get("action", "talk")
            logger.info(f"Intent resolved -> {data}")

            if act == "exit":
                if not any(k in low for k in ["quit", "exit", "shut down", "shutdown", "terminate"]):
                    logger.warning(f"Blocked accidental exit intent for: {utterance}")
                    return True
                if "stop listening" in low:
                    self.active_until = 0.0
                    self.force_wake = False
                    self.hud.hide_side_panel()
                    self.hud.update_status("STANDBY", "")
                    return True
                self.speak("Shutting down CHITTI. Goodbye!")
                time.sleep(1.5)
                self.hud._quit_all()
                return False

            if act == "finger_cursor_on":
                self.speak(self.gesture_ctrl.start())
                return True

            if act == "finger_cursor_off":
                self.speak(self.gesture_ctrl.stop())
                return True

            if act == "camera_look":
                self.speak("Looking through the camera now...")
                img_b64 = self.gesture_ctrl.capture_snapshot_b64()
                reply = self.vision_analyst.analyze_camera_view(
                    img_b64, utterance, open_research=("search" in low or "google" in low)
                )
                self.speak(reply, question=utterance, show_panel=True)
                self._remember(utterance, reply)
                return True

            if act == "screen_look":
                self.speak("Checking your screen now...")
                reply = self.vision_analyst.summarize_screen(utterance)
                self.speak(reply, question=utterance, show_panel=True)
                self._remember(utterance, reply)
                return True

            if act == "save_note":
                self.speak("Saving a study note from your screen...")
                reply = self._save_screen_note(utterance)
                self.speak(reply, question=utterance, show_panel=True)
                return True

            if act == "write_code":
                self.speak("Generating code and pasting it now...")
                reply = self._generate_and_paste_code(data.get("spec", utterance))
                self.speak(reply, question=utterance, show_panel=True)
                return True

            if act == "spotify_play":
                query = (data.get("query") or "").strip()
                if not query:
                    self._open_target("spotify")
                    self.speak("Opened Spotify. What song should I play?")
                    return True
                self.speak(f"Playing {query} on Spotify.")
                os.startfile(f"spotify:search:{urllib.parse.quote(query)}")
                time.sleep(3.2)
                # Move focus from search input to Top Result card and play
                for _ in range(3):
                    pyautogui.press("tab")
                    time.sleep(0.15)
                pyautogui.press("enter")
                time.sleep(0.8)
                pyautogui.press("space")
                return True

            if act == "youtube_play" or (act == "open_and_search" and (data.get("site") or "").strip().lower() == "youtube"):
                query = (data.get("query") or "").strip()
                if not query:
                    self._open_target("youtube")
                    self.speak("Opened YouTube. What video should I play?")
                    return True
                self.speak(f"Playing {query} on YouTube.")
                search_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(query)}"
                try:
                    req = urllib.request.Request(search_url, headers={"User-Agent": "Mozilla/5.0"})
                    html = urllib.request.urlopen(req, timeout=4).read().decode("utf-8", errors="ignore")
                    vids = re.findall(r'"videoId":"([a-zA-Z0-9_-]{11})"', html)
                    if vids:
                        webbrowser.open(f"https://www.youtube.com/watch?v={vids[0]}")
                        return True
                except Exception:
                    pass
                webbrowser.open(search_url)
                return True

            if act == "whatsapp_send":
                contact = (data.get("contact") or "").strip()
                msg_text = (data.get("message") or "").strip()
                send_now = bool(data.get("send_now", False))
                self._open_target("whatsapp")
                if not contact:
                    self.speak("Opened WhatsApp. Who should I message?")
                    return True
                self.speak(f"Opening WhatsApp and typing your message to {contact}.")
                time.sleep(2.8)
                pyautogui.hotkey("ctrl", "f")
                time.sleep(0.4)
                self._reliable_type(contact, press_enter=False)
                time.sleep(1.0)
                pyautogui.press("down")
                time.sleep(0.2)
                pyautogui.press("enter")
                time.sleep(0.4)
                if msg_text:
                    self._reliable_type(msg_text, press_enter=send_now)
                return True

            if act == "open_and_search":
                site = (data.get("site") or "google").strip().lower()
                query = (data.get("query") or "").strip()
                if "youtube" in site and query:
                    webbrowser.open(f"https://www.youtube.com/results?search_query={urllib.parse.quote(query)}")
                    self.speak(f"Opened YouTube and searched for {query}.")
                    return True
                if "google" in site and query:
                    webbrowser.open(f"https://www.google.com/search?q={urllib.parse.quote(query)}")
                    self.speak(f"Searched Google for {query}.")
                    return True
                if "amazon" in site and query:
                    webbrowser.open(f"https://www.amazon.in/s?k={urllib.parse.quote(query)}")
                    self.speak(f"Opened Amazon and searched for {query}.")
                    return True
                self._open_target(site)
                time.sleep(2.5)
                self.speak(self._reliable_search(query))
                return True

            if act == "multi_step_task":
                goal = data.get("goal", utterance)
                self.speak("Working on that now...")
                res = self.actor.execute_autonomous_goal(goal)
                self.speak(res, question=utterance)
                return True

            if act == "edit_text":
                mode = data.get("mode", "clear_all")
                if mode == "clear_all":
                    pyautogui.hotkey("ctrl", "a")
                    time.sleep(0.03)
                    pyautogui.press("backspace")
                elif mode == "clear_line":
                    pyautogui.press("home")
                    time.sleep(0.02)
                    pyautogui.hotkey("shift", "end")
                    time.sleep(0.02)
                    pyautogui.press("backspace")
                elif mode == "delete_word":
                    pyautogui.hotkey("ctrl", "backspace")
                elif mode == "replace_all":
                    pyautogui.hotkey("ctrl", "a")
                    time.sleep(0.03)
                    pyautogui.press("backspace")
                    time.sleep(0.03)
                    self._reliable_type(data.get("text", ""), press_enter=False)
                return True

            if act == "type_text":
                txt = data.get("text", "")
                enter_flag = bool(data.get("press_enter", False))
                res = self._reliable_type(txt, press_enter=enter_flag)
                self.hud.update_status("SPEAKING", res)
                return True

            if act == "key_combo":
                keys = data.get("keys", [])
                res = self.actor.press_keys(keys)
                self.hud.update_status("SPEAKING", res)
                return True

            if act == "search_box":
                res = self._reliable_search(data.get("query", ""))
                self.speak(res)
                return True

            if act == "fill_form":
                self.speak(self.actor.auto_fill_form())
                return True

            if act == "open_app":
                self.speak(self._open_target(data.get("target", "")))
                return True

            if act == "scroll":
                d = data.get("direction", "down")
                if d == "up":
                    pyautogui.scroll(650)
                elif d == "down":
                    pyautogui.scroll(-650)
                elif d == "left":
                    pyautogui.hscroll(-650)
                elif d == "right":
                    pyautogui.hscroll(650)
                return True

            # Use live web + personal notes knowledge engine + structured bullet format
            if len(utterance.split()) >= 2:
                reply = self._answer_with_knowledge(utterance)
            else:
                reply = data.get("reply", "How can I help you?")
            self.speak(reply, question=utterance, show_panel=True)
            self._remember(utterance, reply)
            return True

        except Exception as e:
            logger.exception(f"Brain error: {e}")
            self.speak("I hit a small error. Please say that again.")
            return True

    def _remember(self, user_msg: str, assistant_msg: str) -> None:
        self.chat_history.append({"role": "user", "content": user_msg})
        self.chat_history.append({"role": "assistant", "content": assistant_msg})
        if len(self.chat_history) > 10:
            self.chat_history = self.chat_history[-10:]

    def _native_hotkey_loop(self) -> None:
        """Registers native OS-level global hotkeys + Ctrl+Shift edge detector."""
        user32 = ctypes.windll.user32
        MOD_ALT = 0x0001
        MOD_CONTROL = 0x0002
        MOD_SHIFT = 0x0004
        MOD_NOREPEAT = 0x4000
        WM_HOTKEY = 0x0312
        VK_CONTROL = 0x11
        VK_SHIFT = 0x10

        user32.RegisterHotKey(None, 1, MOD_CONTROL | MOD_NOREPEAT, 0x20)
        user32.RegisterHotKey(None, 2, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 0x43)
        user32.RegisterHotKey(None, 3, MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT, 0x20)

        msg = wintypes.MSG()
        ctrl_shift_held = False

        while self.running:
            try:
                if user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
                    if msg.message == WM_HOTKEY:
                        self.trigger_manual_wake()

                ctrl_down = bool(user32.GetAsyncKeyState(VK_CONTROL) & 0x8000)
                shift_down = bool(user32.GetAsyncKeyState(VK_SHIFT) & 0x8000)
                if ctrl_down and shift_down:
                    if not ctrl_shift_held:
                        ctrl_shift_held = True
                        self.trigger_manual_wake()
                else:
                    ctrl_shift_held = False
            except Exception as e:
                logger.warning(f"Hotkey poll recovered: {e}")

            time.sleep(0.05)

        for hk_id in (1, 2, 3):
            user32.UnregisterHotKey(None, hk_id)

    def _voice_loop(self) -> None:
        self._ensure_ollama_running()
        warmup_transcriber(model_size="small")
        self._warmup_llm()
        logger.info("Faster-Whisper warmed up. Entering STANDBY wake loop.")
        self.hud.update_status("STANDBY", "")

        while self.running:
            try:
                if time.time() >= self.active_until and not self.force_wake:
                    self.hud.update_status("STANDBY", "")
                spoken = self.listen_naturally()
                if spoken and not self.understand_and_act(spoken):
                    break
            except Exception as e:
                logger.exception(f"Voice loop recovered from error: {e}")
                time.sleep(0.8)

    def shutdown(self) -> None:
        logger.info("Shutting down CHITTI agent cleanly.")
        self.running = False
        self.stop_speaking()
        self.gesture_ctrl.stop()

    def run(self) -> None:
        threading.Thread(target=self._native_hotkey_loop, daemon=True).start()
        threading.Thread(target=self._voice_loop, daemon=True).start()
        try:
            self.hud.run()
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()


if __name__ == "__main__":
    agent = ChittiJarvisAgent()
    agent.run()
