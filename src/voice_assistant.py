import json
import os
import re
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

try:
    from vosk import KaldiRecognizer, Model as VoskModel  # type: ignore
except Exception:
    KaldiRecognizer = None  # type: ignore
    VoskModel = None  # type: ignore

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ai.rag_engine import ChittiRAGEngine
from audio.neural_tts import ChittiNeuralTTS
from automation.browser_agent import ChittiBrowserAgent
from automation.screen_agent import ChittiScreenAgent
from automation.vision_qa import ChittiVisionQA
from automation.workspace_agent import ChittiWorkspaceAgent

try:
    from ai.knowledge_engine import ChittiKnowledgeEngine  # type: ignore
except Exception:
    ChittiKnowledgeEngine = None  # type: ignore

OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "qwen3:4b-instruct"
WAKE_WORD = "chitti"
VOSK_MODEL_PATH = r"C:\CHITTI\models\vosk-model-small-en-us-0.15"
STATUS_FILE = Path(r"C:\CHITTI\status.json")

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05


class ChittiVoiceAssistant:
    def __init__(self) -> None:
        self._set_hud_state("Starting", "Booting CHITTI engines...")
        self.last_typed_text: str = ""
        self.chat_history: deque[dict[str, str]] = deque(maxlen=10)

        self.screen_agent = ChittiScreenAgent(ollama_url=OLLAMA_URL, vision_model="qwen3-vl:4b")
        self.vision_qa = ChittiVisionQA(ollama_url=OLLAMA_URL, vision_model="qwen3-vl:4b")
        self.browser_agent = ChittiBrowserAgent()
        self.workspace_agent = ChittiWorkspaceAgent(ollama_url=OLLAMA_URL, chat_model=CHAT_MODEL)
        self.rag_engine = ChittiRAGEngine(ollama_url=OLLAMA_URL, chat_model=CHAT_MODEL)
        self.knowledge_engine: Any = (
            ChittiKnowledgeEngine(r"C:\CHITTI\knowledge") if ChittiKnowledgeEngine else None
        )

        self.tts = ChittiNeuralTTS(voice="bm_george", speed=1.08)

        threading.Thread(target=self._warmup_llm, daemon=True).start()
        self._set_hud_state("Starting", "Loading CUDA Whisper...")
        self.whisper = WhisperModel("small", device="cuda", compute_type="float16")
        self._set_hud_state("Listening", "Ready — Say 'Chitti'")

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
                    "options": {"num_ctx": 2048},
                },
                timeout=45,
            )
        except Exception as exc:
            print(f"[CHITTI] Ollama warmup skipped: {exc}", flush=True)

    def speak(self, text: str) -> None:
        if not text.strip():
            return
        self._set_hud_state("Speaking", text[:80])
        self.tts.speak(text)
        self._set_hud_state("Listening", "Ready — Say 'Chitti'")

    def _format_history(self) -> str:
        if not self.chat_history:
            return "None"
        return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in self.chat_history)

    # ------------------------------------------------------------------
    # BACKGROUND AUTO FACT-EXTRACTION TO CHROMADB
    # ------------------------------------------------------------------
    def _extract_and_save_fact_bg(self, user_text: str) -> None:
        if len(user_text.split()) < 4 or user_text.strip().endswith("?"):
            return

        prompt = f"""Extract any permanent personal fact, exam date, project detail, or preference from the user's message.
If there is NO personal fact worth remembering long-term (e.g. it's just a command like 'press F11' or 'scroll down'), return {{"save": false}}.
Otherwise return {{"save": true, "title": "Short Topic", "fact": "Clean standalone sentence"}}.

User message: "{user_text}"
Return ONLY JSON:"""
        try:
            res = requests.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": CHAT_MODEL,
                    "prompt": prompt,
                    "format": "json",
                    "stream": False,
                    "keep_alive": -1,
                    "options": {"num_ctx": 1024, "temperature": 0.0},
                },
                timeout=10,
            ).json()
            data = json.loads(res.get("response", "{}"))
            if data.get("save") and data.get("fact"):
                self.rag_engine.add_note(
                    str(data.get("title", "Auto Memory")),
                    str(data["fact"]),
                )
                print(f"[CHITTI Memory Saved]: {data['fact']}", flush=True)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 1. ZERO-LATENCY FAST-PATHS (<50ms) + VISION + BROWSER + WORKSPACE
    # ------------------------------------------------------------------
    def _try_instant_fastpath(self, text: str) -> str | None:
        t = text.strip()
        low = t.lower()

        screen_triggers = (
            "on my screen", "on the screen", "read this error", "read the screen",
            "what is this error", "describe screen", "screen lo em undi", "screen chudu",
        )
        if any(phrase in low for phrase in screen_triggers):
            return self.vision_qa.describe_screen(t)

        webcam_triggers = (
            "in front of camera", "on camera", "what am i holding", "look at this",
            "webcam", "camera lo em undi", "camera chudu",
        )
        if any(phrase in low for phrase in webcam_triggers):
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

        # Explicit dictation only ("type this: hello"). A bare "type of ..." or
        # "write a function ..." is a question for the LLM, not text to type.
        dictation = re.match(r"^(?:type|write)\s+this\s*[:,]?\s+(.+)$", t, re.IGNORECASE)
        if dictation:
            payload = dictation.group(1).strip()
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

    # ------------------------------------------------------------------
    # 2. MULTI-STEP SCREEN, KEYBOARD, MOUSE & DRAG AUTOMATION
    # ------------------------------------------------------------------
    def _try_screen_automation(self, user_text: str) -> str | None:
        low = user_text.lower().strip()
        # Whole-word match only: substring matching made "it" fire inside
        # "write"/"with", sending almost every sentence to the slow planner.
        action_pattern = (
            r"\b(click|press|drag|scroll|close|open|select|alt|ctrl|shift|"
            r"f1|f2|f3|f4|f5|f11|f12|kottu|teesey|nokku|chey|button|tab|mouse|"
            r"shut\s?down)\b"
        )
        if not re.search(action_pattern, low):
            return None

        if "shut down" in low or "shutdown" in low:
            os.system("shutdown /s /t 10")
            return "Shutting down Windows in 10 seconds."

        planner_prompt = f"""Convert the user's desktop command (English or Telugu) into a JSON execution plan.
Use RECENT CONVERSATION to resolve pronouns like "close it" or "click that".
Available ops:
- {{"op": "keys", "keys": ["alt", "f4"]}}
- {{"op": "click_text", "target": "Visible Button or Tab Name"}}
- {{"op": "drag_text", "from": "Source Label", "to": "Target Label"}}
- {{"op": "mouse", "action": "click"|"double_click"|"right_click"|"scroll", "direction": "up"|"down", "amount": 500}}
- {{"op": "wait", "sec": 0.4}}

If the user is ONLY asking a question (not requesting a desktop action), return {{"steps": []}}.
RECENT CONVERSATION:
{self._format_history()}

User command: "{user_text}"
Return ONLY valid JSON:"""

        try:
            res = requests.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": CHAT_MODEL,
                    "prompt": planner_prompt,
                    "format": "json",
                    "stream": False,
                    "keep_alive": -1,
                    "options": {"num_ctx": 2048, "temperature": 0.0},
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
            print(f"[CHITTI] Automation planner error: {exc}", flush=True)

        return None

    # ------------------------------------------------------------------
    # 3. STREAMING KOKORO TTS + OFFLINE CHROMADB RAG
    # ------------------------------------------------------------------
    def _stream_llm_and_speak(self, prompt: str) -> str:
        self._set_hud_state("Thinking", "Streaming response...")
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
                    "options": {"num_ctx": 2048, "temperature": 0.3},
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
            "Use the recent conversation context if the user asks a follow-up question. "
            "Answer concisely in 1-2 sentences.\n\n"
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
                    "options": {"num_ctx": 2048, "temperature": 0.3},
                },
                timeout=15,
            ).json()
            return str(res.get("response", "")).strip() or "I did not get a response."
        except Exception as exc:
            return f"Local LLM error: {exc}"

    # ------------------------------------------------------------------
    # 4. MAIN UNIFIED COMMAND ROUTER
    # ------------------------------------------------------------------
    def process_command(self, transcript: str, speak_streamed: bool = False) -> str:
        text = transcript.strip()
        if not text:
            return ""
        print(f"[USER]: {text}", flush=True)
        self._set_hud_state("Thinking", text[:60])

        # Auto-memory only on an explicit request. Running an LLM extractor on
        # every utterance competes with the real answer and can store
        # hallucinated "facts" that RAG then treats as ground truth.
        if re.match(r"^(?:remember|note|save)\b", text, re.IGNORECASE):
            threading.Thread(target=self._extract_and_save_fact_bg, args=(text,), daemon=True).start()

        direct_reply = self._try_instant_fastpath(text) or self._try_screen_automation(text)
        if direct_reply is not None:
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

    # ------------------------------------------------------------------
    # 5. WAKE-WORD LOOP (VOSK IF PRESENT, AUTO WHISPER FALLBACK)
    # ------------------------------------------------------------------
    def _record_command_whisper(self, seconds: float = 4.2, sample_rate: int = 16000) -> str:
        audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
        sd.wait()
        flat = audio.flatten()
        if float(np.abs(flat).max()) < 0.003:
            return ""
        segments, _ = self.whisper.transcribe(flat, beam_size=1, vad_filter=True)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        if text:
            print(f"[HEARD]: {text}", flush=True)
        return text

    def _run_whisper_wake_loop(self) -> None:
        self._set_hud_state("Listening", "Ready (CUDA Whisper) — Say 'Chitti'")
        self.speak("Chitti online.")
        # Word-boundary aliases; "city"/"kitty" removed (false wakes on
        # "electricity", "capital city").
        wake_re = re.compile(r"\b(chitti|chitty|chiti|cheetah)\b")
        while True:
            heard = self._record_command_whisper(seconds=3.2)
            if not heard:
                continue
            low = heard.lower().strip()
            m = wake_re.search(low)
            if m:
                after_wake = low[m.end():].strip(" ,.!?")
                if len(after_wake.split()) >= 2:
                    self.process_command(after_wake, speak_streamed=True)
                else:
                    self.speak("Yes?")
                    cmd = self._record_command_whisper(seconds=4.5)
                    if cmd:
                        self.process_command(cmd, speak_streamed=True)
                time.sleep(0.15)

    def run_forever(self) -> None:
        if VoskModel is None or KaldiRecognizer is None or not Path(VOSK_MODEL_PATH).exists():
            print("[CHITTI] Using CUDA Faster-Whisper wake loop.", flush=True)
            self._run_whisper_wake_loop()
            return

        vosk_model = VoskModel(VOSK_MODEL_PATH)
        recognizer = KaldiRecognizer(vosk_model, 16000)
        self._set_hud_state("Listening", "Ready — Say 'Chitti'")
        self.speak("Chitti online.")

        with sd.RawInputStream(samplerate=16000, blocksize=4000, dtype="int16", channels=1) as stream:
            while True:
                data, _ = stream.read(4000)
                if recognizer.AcceptWaveform(bytes(data)):
                    heard = json.loads(recognizer.Result()).get("text", "").lower()
                    if WAKE_WORD in heard:
                        after_wake = heard.split(WAKE_WORD, 1)[-1].strip()
                        if len(after_wake.split()) >= 2:
                            self.process_command(after_wake, speak_streamed=True)
                        else:
                            self.speak("Yes?")
                            cmd = self._record_command_whisper(seconds=4.5)
                            if cmd:
                                self.process_command(cmd, speak_streamed=True)
                        time.sleep(0.15)


if __name__ == "__main__":
    assistant = ChittiVoiceAssistant()
    assistant.run_forever()