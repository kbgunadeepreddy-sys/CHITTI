import datetime
import difflib
import inspect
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

from config import KNOWLEDGE_DIR, PID_FILE, STATUS_FILE, VOSK_MODEL_PATH  # PID_FILE: HUD stop button kills only this process

OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "qwen3:4b-instruct"
VISION_MODEL = "qwen3-vl:4b"
STATUS_FILE = Path(r"C:\CHITTI\status.json")
# The HUD\'s stop button reads this to kill ONLY this process, not every pythonw.exe.
PID_FILE = Path(r"C:\CHITTI\chitti.pid")
CONFIRM_WINDOW_SEC = 15.0
BOOT_LOG = Path(r"C:\CHITTI\chitti_boot.log")
MIC_DEVICE_INDEX = int(os.environ.get("CHITTI_MIC", "1"))  # 1 = Realtek Microphone Array

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01

# ======================================================================================
# TUNABLES
# ======================================================================================
# --- Wake / standby behaviour ---------------------------------------------------------
ACTIVE_WINDOW_SEC = 30.0        # after any command, no "Chitti" needed for this long
STANDBY_DIRECT_COMMANDS = True  # in standby, clear commands ("open notepad") run without "Chitti".
                                # Set False if the room/TV triggers it by accident.
WAKE_SCAN_WORDS = 6             # "Chitti" may appear anywhere in the first N words

# --- LLM ---------------------------------------------------------------------------------
LLM_NUM_CTX = 2048  # ONE value for every call: Ollama reloads the model when num_ctx changes
MAX_PLAN_STEPS = 8

# --- Microphone / speech detection ----------------------------------------------------
SAMPLE_RATE = 16000
BLOCK_SEC = 0.05                          # 50 ms blocks -> fast, precise speech onset
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_SEC)
PRE_ROLL_BLOCKS = int(0.6 / BLOCK_SEC)    # always keep the last 0.6 s so the first word is never cut
ONSET_BLOCKS = 2                          # 100 ms of sound before we call it speech (ignores key clicks)
MIN_SPEECH_BLOCKS = 5                     # < 250 ms of speech = noise, drop it
MIN_SPEECH_RMS = 0.0020                   # absolute floor for the speech threshold
NOISE_MULT = 3.0                          # speech must be this many times louder than the room noise
HIGHPASS_HZ = 70.0                        # removes fan / desk rumble before Whisper
TARGET_PEAK = 0.9                         # peak-normalise quiet speech to this level
MAX_GAIN = 25.0                           # never boost more than this (avoids amplifying pure noise)

# --- Whisper ----------------------------------------------------------------------------
# First entry is tried first; if it cannot load (no VRAM, no internet for the first download)
# the next one is used. Override the first with:  set CHITTI_WHISPER=small.en
WHISPER_CANDIDATES = [
    (os.environ.get("CHITTI_WHISPER") or "distil-large-v3", "int8_float16"),
    ("small.en", "int8_float16"),
    ("small", "int8_float16"),
]
# Words Whisper should be able to spell. Add the names/songs/places you say often.
VOCAB = [
    "Chitti", "YouTube", "Spotify", "WhatsApp", "Notepad", "Chrome", "VS Code", "GitHub", "LinkedIn",
    "Gmail", "Google", "Amazon", "Netflix", "Hyderabad", "Mumbai", "hackathon", "Python", "C++",
    "JavaScript", "SQL", "DSA", "LeetCode", "Ollama", "CUDA",
]
WHISPER_PROMPT = "Chitti. " + ", ".join(VOCAB) + "."
WHISPER_HALLUCINATIONS = {
    "you", "thank you", "thanks", "thanks for watching", "thank you for watching", "bye", "okay", "ok",
    "subscribe to my channel", "please subscribe", "what", "go to www.google.com for more information",
}

# ======================================================================================
# TEXT HELPERS (pure functions - no hardware needed)
# ======================================================================================
_WORD_RE = re.compile(r"[A-Za-z0-9']+")

# Whisper writes "Chitti" many ways. Strong aliases wake from any of the first few words.
WAKE_STRONG = {
    "chitti", "chitty", "chiti", "chity", "chittie", "chitthi", "cheeti", "cheetie", "cheety", "cheeti",
}
# Weak aliases are real English words ("city"), so they only count as the very first word.
WAKE_WEAK = {"city", "citi", "kitty", "cheetah", "jitti"}
WAKE_FILLERS = {"hey", "hi", "hello", "ok", "okay", "yo", "ya", "so", "um", "uh"}

SLEEP_PHRASES = (
    "that's all", "that is all", "thats all", "go to sleep", "stop listening", "stand by", "standby",
    "never mind", "nevermind", "goodbye", "good bye", "dismiss",
)

# Phrases Whisper commonly splits/misspells -> what the command parser expects.
PHRASE_FIXES: list[tuple[str, str]] = [
    (r"\byou\s+tube\b", "youtube"),
    (r"\bnote\s+pad\b", "notepad"),
    (r"\bwhat'?s\s*app\b", "whatsapp"),
    (r"\bwhats\s+app\b", "whatsapp"),
    (r"\bv\.?\s*s\.?\s+code\b", "vs code"),
    (r"\bvisual\s+studio\s+code\b", "vs code"),
    (r"\bg\s+mail\b", "gmail"),
    (r"\bgit\s+hub\b", "github"),
    (r"\bspot\s*if(?:y|ie)\b", "spotify"),
    (r"\bgoogle\s+chrome\b", "chrome"),
    (r"\btask\s+manager\b", "task manager"),
]

ACTION_VERBS = {
    "open", "launch", "start", "run", "type", "write", "dictate", "search", "play", "find", "google",
    "click", "press", "hit", "tap", "drag", "scroll", "close", "minimize", "minimise", "maximize",
    "maximise", "switch", "go", "navigate", "visit", "take", "save", "copy", "paste", "select", "undo",
    "redo", "zoom", "mute", "unmute", "pause", "resume", "replace", "shut", "shutdown",
    "kottu", "teesey", "nokku", "chey",   # Telugu action verbs you already use
}
ACTION_HINTS = {"tab", "button", "mouse", "alt", "ctrl", "shift", "f1", "f2", "f3", "f4", "f5", "f11", "f12"}
QUESTION_WORDS = {
    "what", "whats", "when", "where", "who", "whom", "whose", "why", "how", "which", "is", "are", "was",
    "were", "do", "does", "did", "can", "could", "will", "would", "should", "explain", "define", "tell",
    "describe", "give", "list", "summarize", "summarise",
}
# In standby (no "Chitti") only commands that START with one of these are accepted.
DIRECT_COMMAND_VERBS = {
    "open", "launch", "start", "search", "play", "type", "click", "press", "scroll", "close", "minimize",
    "maximize", "switch", "youtube", "spotify", "google", "amazon", "mute", "unmute",
}
_POLITE_RE = re.compile(
    r"^(?:(?:hey|ok|okay|please|just|then|now|and|also|can you|could you|would you|will you|"
    r"i want you to|i want to|i need you to|i would like you to|go ahead and)\s+)+",
    re.IGNORECASE,
)
_COMPOUND_RE = re.compile(
    r"\b(?:and then|then|after that|afterwards|"
    r"and (?:open|type|write|click|press|close|scroll|go|switch|minimize|maximize|take))\b",
    re.IGNORECASE,
)


def normalize_transcript(text: str) -> str:
    """Fix the usual Whisper splits ("you tube", "note pad") without touching the user's casing."""
    out = text.strip()
    for pattern, repl in PHRASE_FIXES:
        out = re.sub(pattern, repl, out, flags=re.IGNORECASE)
    return out


def _is_wake_token(tok: str, idx: int) -> bool:
    tok = tok.lower()
    if tok in WAKE_STRONG:
        return True
    if idx == 0 and tok in WAKE_WEAK:
        return True
    return len(tok) >= 5 and difflib.SequenceMatcher(None, tok, "chitti").ratio() >= 0.8


def split_wake(text: str) -> tuple[bool, str]:
    """Find "Chitti" in the first few words. Returns (woke, command_after_it).

    "Hey Chitti, open Notepad" -> (True, "open Notepad")
    "open Notepad Chitti"      -> (True, "open Notepad")
    "Chitti"                   -> (True, "")
    """
    for idx, m in enumerate(_WORD_RE.finditer(text)):
        if idx >= WAKE_SCAN_WORDS:
            break
        if _is_wake_token(m.group(), idx):
            after = text[m.end():].strip(" ,.!?;:-")
            if after:
                return True, after
            before = [w for w in _WORD_RE.findall(text[:m.start()]) if w.lower() not in WAKE_FILLERS]
            return True, " ".join(before)
    return False, text.strip()


def is_sleep_phrase(text: str) -> bool:
    low = text.lower().strip(" ,.!?")
    return any(low == p or low.startswith(p + " ") for p in SLEEP_PHRASES)


def _strip_polite(text: str) -> str:
    return _POLITE_RE.sub("", text.strip()).strip()


def wants_action(text: str) -> bool:
    """True when the utterance sounds like "do something on the PC" rather than a question."""
    words = [w.lower() for w in _WORD_RE.findall(_strip_polite(text))]
    if not words:
        return False
    if words[0] in ACTION_VERBS:
        return True
    if words[0] in QUESTION_WORDS:
        return False
    return any(w in ACTION_VERBS or w in ACTION_HINTS for w in words)


def looks_like_direct_command(text: str) -> bool:
    """Standby gate: a clear imperative ("open notepad", "search X on youtube") without 'Chitti'."""
    words = [w.lower() for w in _WORD_RE.findall(_strip_polite(text))]
    return len(words) >= 2 and words[0] in DIRECT_COMMAND_VERBS


# What the action planner may emit. Anything else is dropped.
PLAN_FIELDS: dict[str, tuple[str, ...]] = {
    "open_app": ("target",),
    "open_url": ("url",),
    "youtube_search": ("query",),
    "spotify_search": ("query",),
    "amazon_search": ("query",),
    "web_search": ("query",),
    "type_text": ("text",),
    "keys": ("keys",),
    "click_text": ("target",),
    "drag_text": ("from", "to"),
    "scroll": (),
    "wait": (),
}
KEY_ALIASES = {"control": "ctrl", "windows": "win", "return": "enter", "escape": "esc", "delete": "del"}

PLANNER_PROMPT = """You control a Windows PC by voice. Turn the command into a JSON plan: {{"steps":[...]}}.
Allowed ops (use ONLY these):
{{"op":"open_app","target":"notepad"}}
{{"op":"open_url","url":"https://example.com"}}
{{"op":"youtube_search","query":"..."}}
{{"op":"spotify_search","query":"..."}}
{{"op":"amazon_search","query":"..."}}
{{"op":"web_search","query":"..."}}
{{"op":"type_text","text":"..."}}
{{"op":"keys","keys":["ctrl","s"]}}
{{"op":"click_text","target":"visible button or link name"}}
{{"op":"drag_text","from":"source","to":"destination"}}
{{"op":"scroll","direction":"down","amount":600}}
{{"op":"wait","sec":1}}
Rules: put steps in the order they must happen. Split "A and B" into separate steps. If the command is a question or chat and not an action on the PC, return {{"steps":[]}}.
Examples:
"open notepad and type hello world" -> {{"steps":[{{"op":"open_app","target":"notepad"}},{{"op":"type_text","text":"hello world"}}]}}
"search lofi beats on youtube" -> {{"steps":[{{"op":"youtube_search","query":"lofi beats"}}]}}
"open chrome and search python tutorials on google" -> {{"steps":[{{"op":"open_app","target":"chrome"}},{{"op":"web_search","query":"python tutorials"}}]}}
"open notepad type my plan then save it" -> {{"steps":[{{"op":"open_app","target":"notepad"}},{{"op":"type_text","text":"my plan"}},{{"op":"keys","keys":["ctrl","s"]}}]}}
"close this tab and open a new one" -> {{"steps":[{{"op":"keys","keys":["ctrl","w"]}},{{"op":"keys","keys":["ctrl","t"]}}]}}
"what is recursion" -> {{"steps":[]}}
"when is my hackathon" -> {{"steps":[]}}
Command: "{command}"
JSON:"""


def _extract_youtube_query(cmd: str) -> str:
    s = cmd.strip()
    s = re.sub(r"^(?:please\s+)?(?:search|find|play)\s+(?:on\s+)?youtube\s+(?:for\s+|that\s+)?", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+(?:on|in)\s+youtube$", "", s, flags=re.IGNORECASE)
    return s.strip(" .!?\"")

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
        self._speaking = False
        self._quiet_until = 0.0  # short tail so the mic does not catch the end of our own voice
        threading.Thread(target=self._worker, daemon=True).start()

    def is_busy(self) -> bool:
        return self._speaking or not self._q.empty() or time.monotonic() < self._quiet_until

    def wait_idle(self, timeout: float = 20.0) -> None:
        deadline = time.monotonic() + timeout
        while self.is_busy() and time.monotonic() < deadline:
            time.sleep(0.03)

    def _worker(self) -> None:
        while True:
            text = self._q.get()
            if not text:
                continue
            self._speaking = True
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
                self._speaking = False
                self._quiet_until = time.monotonic() + 0.35
                if self._q.empty():
                    self._status_cb("Listening", "Ready — Say 'Chitti'")

    def say(self, text: str, flush: bool = True) -> None:
        """flush=True drops anything still waiting (a new command interrupts the old reply).
        Streamed sentences of ONE reply use flush=False so the middle sentences are not lost."""
        if text.strip():
            if flush:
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
        self._shutdown_asked_at: float = 0.0   # when we asked "say confirm"
        self._shutdown_started_at: float = 0.0  # when shutdown /s was issued
        self.active_until: float = 0.0  # Keeps follow-up window open without repeating 'Chitti'

        # Microphone state: ONE stream stays open for the whole session, so nothing said while
        # Whisper is busy transcribing is lost, and the last 0.6 s are always available as pre-roll.
        self._mic_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=int(40 / BLOCK_SEC))
        self._mic_stream: Any = None
        self._noise_floor: float = 0.0008
        self._preroll: deque[np.ndarray] = deque(maxlen=PRE_ROLL_BLOCKS)

        self._screen_agent: Any = None
        self._vision_qa: Any = None
        self._browser_agent: Any = None
        self._workspace_agent: Any = None
        self._rag_engine: Any = None
        self._knowledge_engine: Any = None

        self.tts = AsyncFastTTS(self._set_hud_state)
        self.whisper, self.whisper_name = self._load_whisper()
        # Older faster-whisper builds lack some arguments (e.g. hotwords): only pass what exists.
        self._whisper_params = set(inspect.signature(self.whisper.transcribe).parameters)

        threading.Thread(target=self._warmup_llm, daemon=True).start()
        boot_ms = (time.perf_counter() - t0) * 1000
        log_boot(f"CHITTI READY in {boot_ms:.0f} ms. Speak now!")
        self._set_hud_state("Listening", "Ready — Say 'Chitti'")

    def _load_whisper(self) -> tuple[Any, str]:
        last_exc: Exception | None = None
        for name, compute_type in WHISPER_CANDIDATES:
            try:
                model = WhisperModel(name, device="cuda", compute_type=compute_type)
                log_boot(f"Whisper '{name}' ready on CUDA ({compute_type}).")
                return model, name
            except Exception as exc:  # no VRAM, model not downloadable, ...
                last_exc = exc
                log_boot(f"Whisper '{name}' could not load: {exc}")
        raise RuntimeError(f"No Whisper model could be loaded: {last_exc}")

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
                self._knowledge_engine = ChittiKnowledgeEngine(str(KNOWLEDGE_DIR))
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
                    "options": {"num_ctx": LLM_NUM_CTX, "num_predict": 4},
                },
                timeout=30,
            )
            log_boot("Ollama GPU pinned.")
        except Exception as exc:
            log_boot(f"Ollama warmup skipped: {exc}")

    def speak(self, text: str, flush: bool = True) -> None:
        if text.strip():
            log_boot(f"[SPEAK]: {text}")
            self.tts.say(text, flush=flush)

    def _format_history(self) -> str:
        if not self.chat_history:
            return "None"
        return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in self.chat_history)

    def _launch_app_or_url(self, target: str, fuzzy: bool = False) -> str | None:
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
        if fuzzy and target not in quick_urls and target not in quick_apps:
            # "note bad" / "whatsap" -> nearest known app (only for explicit "open X" requests)
            close = difflib.get_close_matches(target, [*quick_urls, *quick_apps], n=1, cutoff=0.8)
            if close:
                target = close[0]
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

        # Natural & compound YouTube / Spotify / Google Search phrasing.
        # Multi-step requests ("search X on google and then open the first result") are NOT a single
        # search: skip these shortcuts so the action planner below can run every step.
        compound = bool(_COMPOUND_RE.search(low))
        yt_match = re.match(
            r"^(?:open\s+youtube\s*(?:and|,)\s*)?(?:search|play|find|type)\s+(?:for\s+)?(.+?)\s+(?:on|in)\s+youtube(?:\s+search\s+bar)?$",
            low,
        ) or re.match(
            r"^open\s+youtube\s*(?:and|,)\s*(?:search|play|find|type)\s+(?:for\s+)?(.+)$",
            low,
        )
        if yt_match and not compound:
            query_text = yt_match.group(1).strip(" ,.")
            q = urllib.parse.quote_plus(query_text)
            webbrowser.open(f"https://www.youtube.com/results?search_query={q}")
            return f"Searching YouTube for {query_text}."

        sp_match = re.match(
            r"^(?:open\s+spotify\s*(?:and|,)\s*)?(?:search|play|find|type)\s+(?:for\s+)?(.+?)\s+(?:on|in)\s+spotify(?:\s+search\s+bar)?$",
            low,
        ) or re.match(
            r"^open\s+spotify\s*(?:and|,)\s*(?:search|play|find|type)\s+(?:for\s+)?(.+)$",
            low,
        )
        if sp_match and not compound:
            query_text = sp_match.group(1).strip(" ,.")
            q = urllib.parse.quote_plus(query_text)
            webbrowser.open(f"https://open.spotify.com/search/{q}")
            return f"Searching Spotify for {query_text}."

        gg_match = re.match(
            r"^(?:open\s+google\s*(?:and|,)\s*)?(?:search|google)\s+(?:for\s+)?(.+?)(?:\s+on\s+google)?$",
            low,
        )
        if gg_match and not compound and not low.startswith(("search youtube", "search spotify", "search amazon")):
            query_text = gg_match.group(1).strip(" ,.")
            q = urllib.parse.quote_plus(query_text)
            webbrowser.open(f"https://www.google.com/search?q={q}")
            return f"Searching Google for {query_text}."

        # "open whatsapp and type hello" -> quick path. ANY other "open X and <something else>"
        # used to open X and silently drop the rest; now it goes to the action planner instead.
        if " and " in low and low.startswith(("open ", "launch ", "start ")):
            parts = re.split(r"\s+and\s+", t, maxsplit=1, flags=re.IGNORECASE)
            first_part, second_part = parts[0], (parts[1] if len(parts) > 1 else "")
            sec_low = re.sub(r"[.!?,]+$", "", second_part.lower()).strip()
            if sec_low.startswith(("type ", "write ")) and len(sec_low.split()) > 1 and not _COMPOUND_RE.search(sec_low):
                target = re.sub(r"^(?:open|launch|start)\s+", "", first_part.lower()).strip()
                launch_msg = self._launch_app_or_url(target, fuzzy=True)
                if launch_msg:
                    payload = second_part.strip().split(" ", 1)[1].strip()
                    time.sleep(1.2)
                    pyautogui.write(payload, interval=0.01)
                    self.last_typed_text = payload
                    return f"{launch_msg} Typed {payload}."
            return None  # multi-step: let the action planner handle every part

        if low.startswith(("open ", "launch ", "start ")):
            target = re.sub(r"^(?:open|launch|start)\s+", "", low).strip()
            launch_msg = self._launch_app_or_url(target, fuzzy=True)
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

        # Explicit dictation only ("type this: hello"). A bare "type of ..." or
        # "write a function ..." is a question for the LLM, not text to type.
        dictation_match = re.match(r"^(?:type|write)\s+this\s*[:,]?\s+(.+)$", t, re.IGNORECASE)
        if dictation_match:
            payload = re.sub(r"[.]+$", "", dictation_match.group(1).strip())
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
            if old_str and old_str in self.last_typed_text and len(self.last_typed_text) <= 500:
                updated = self.last_typed_text.replace(old_str, new_str, 1)
                # Delete only what CHITTI typed (assumes the cursor is still at its end).
                # The old Ctrl+A approach overwrote everything in the focused window.
                pyautogui.press("backspace", presses=len(self.last_typed_text), interval=0.002)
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

        return None

    # ------------------------------------------------------------------------------
    # ACTION AGENT: turns "open notepad and type hello then save it" into real steps
    # ------------------------------------------------------------------------------
    def _try_action_agent(self, user_text: str) -> str | None:
        """Plan and run multi-step PC actions. Returns None when the text is not an action,
        so the caller falls back to Q&A."""
        low = user_text.lower().strip()
        if re.search(r"\bshut\s?down\b", low) and wants_action(user_text):
            # Never power off on a single (possibly misheard) phrase.
            self._shutdown_asked_at = time.time()
            return "Do you really want to shut down? Say confirm within 15 seconds."

        if not wants_action(user_text):
            return None

        steps = self._plan_actions(user_text)
        if not steps:
            return None

        self._set_hud_state("Executing", f"Running {len(steps)} step(s)...")
        try:
            return self._execute_plan(steps)
        finally:
            self._set_hud_state("Listening", "Ready — Say 'Chitti'")

    def _plan_actions(self, user_text: str) -> list[dict[str, Any]]:
        prompt = PLANNER_PROMPT.format(command=user_text.replace('"', "'"))
        try:
            res = requests.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": CHAT_MODEL,
                    "prompt": prompt,
                    "format": "json",
                    "stream": False,
                    "keep_alive": -1,
                    "options": {"num_ctx": LLM_NUM_CTX, "num_predict": 300, "temperature": 0.0},
                },
                timeout=20,
            ).json()
            data = json.loads(res.get("response", "{}"))
        except Exception as exc:
            log_boot(f"Action planner error: {exc}")
            return []
        raw_steps = data.get("steps", []) if isinstance(data, dict) else data
        if not isinstance(raw_steps, list):
            return []
        steps = [s for s in (self._clean_step(r) for r in raw_steps) if s]
        steps = steps[:MAX_PLAN_STEPS]
        log_boot(f"[PLAN]: {steps}")
        return steps

    @staticmethod
    def _clean_step(raw: Any) -> dict[str, Any] | None:
        """Validate one planner step; anything unknown or malformed is dropped."""
        if not isinstance(raw, dict):
            return None
        op = str(raw.get("op", "")).lower().strip()
        if op not in PLAN_FIELDS:
            return None
        step: dict[str, Any] = {"op": op}
        for field in PLAN_FIELDS[op]:
            val = raw.get(field)
            if field == "keys":
                if isinstance(val, str):
                    val = [k for k in re.split(r"[+\s,]+", val) if k]
                if not isinstance(val, list) or not val:
                    return None
                step[field] = [KEY_ALIASES.get(str(k).lower().strip(), str(k).lower().strip()) for k in val][:4]
            else:
                if not isinstance(val, (str, int, float)) or not str(val).strip():
                    return None
                step[field] = str(val).strip()
        if op == "open_url" and not re.match(r"^https?://", step["url"], re.IGNORECASE):
            return None  # no file:, javascript:, etc.
        if op == "type_text":
            step["text"] = step["text"][:500]
        if op == "scroll":
            step["direction"] = "up" if str(raw.get("direction", "down")).lower() == "up" else "down"
            try:
                step["amount"] = max(100, min(3000, int(raw.get("amount", 600))))
            except (TypeError, ValueError):
                step["amount"] = 600
        if op == "wait":
            try:
                step["sec"] = max(0.1, min(5.0, float(raw.get("sec", 1))))
            except (TypeError, ValueError):
                step["sec"] = 1.0
        return step

    def _open_via_start_menu(self, target: str) -> str:
        """Open ANY installed app by typing its name into Windows search (no shell involved)."""
        if not re.fullmatch(r"[\w .+#\-]{1,40}", target):
            return f"I will not open '{target[:30]}'."
        pyautogui.press("win")
        time.sleep(0.6)
        pyautogui.write(target, interval=0.02)
        time.sleep(0.9)
        pyautogui.press("enter")
        return f"Opening {target}."

    def _press_keys(self, keys: list[str]) -> str:
        valid = set(getattr(pyautogui, "KEYBOARD_KEYS", []))
        keys = [k for k in keys if not valid or k in valid]
        if not keys:
            return "I do not know that key."
        if len(keys) == 1:
            pyautogui.press(keys[0])
        else:
            pyautogui.hotkey(*keys)
        return f"Pressed {' + '.join(keys).upper()}."

    def _execute_plan(self, steps: list[dict[str, Any]]) -> str | None:
        results: list[str] = []
        settle = 0.0  # time to let a freshly opened app/page come up before we type or click in it
        needs_focus = {"type_text", "keys", "click_text", "drag_text", "scroll"}
        for step in steps[:MAX_PLAN_STEPS]:
            op = step["op"]
            if settle and op in needs_focus:
                time.sleep(settle)
            settle = 0.0

            if op == "open_app":
                target = step["target"].lower()
                msg = self._launch_app_or_url(target, fuzzy=True) or self._open_via_start_menu(step["target"])
                settle = 1.6
            elif op == "open_url":
                webbrowser.open(step["url"])
                msg = "Opening the page."
                settle = 1.8
            elif op == "youtube_search":
                webbrowser.open("https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(step["query"]))
                msg = f"Searching YouTube for {step['query']}."
                settle = 1.8
            elif op == "spotify_search":
                webbrowser.open("https://open.spotify.com/search/" + urllib.parse.quote_plus(step["query"]))
                msg = f"Searching Spotify for {step['query']}."
                settle = 1.8
            elif op == "amazon_search":
                webbrowser.open("https://www.amazon.in/s?k=" + urllib.parse.quote_plus(step["query"]))
                msg = f"Searching Amazon for {step['query']}."
                settle = 1.8
            elif op == "web_search":
                webbrowser.open("https://www.google.com/search?q=" + urllib.parse.quote_plus(step["query"]))
                msg = f"Searching Google for {step['query']}."
                settle = 1.8
            elif op == "type_text":
                pyautogui.write(step["text"], interval=0.01)
                self.last_typed_text = step["text"]
                msg = f"Typed {step['text'][:60]}."
            elif op == "keys":
                msg = self._press_keys(step["keys"])
            elif op in ("click_text", "drag_text"):
                msg = self.screen_agent.run_plan([step])
            elif op == "scroll":
                amount = step["amount"]
                pyautogui.scroll(-amount if step["direction"] == "down" else amount)
                msg = f"Scrolled {step['direction']}."
            elif op == "wait":
                time.sleep(step["sec"])
                continue
            else:
                continue
            results.append(msg)
            time.sleep(0.15)
        return " ".join(results) if results else None

    def _stream_llm_and_speak(self, prompt: str) -> str:
        self._set_hud_state("Thinking", "Thinking...")
        full_reply = ""
        sentence_buf = ""
        spoke_any = False
        try:
            with requests.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": CHAT_MODEL,
                    "prompt": prompt,
                    "stream": True,
                    "keep_alive": -1,
                    "options": {"num_ctx": LLM_NUM_CTX, "num_predict": 120, "temperature": 0.3},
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
                            # flush only on the first sentence; later ones must queue up, not erase each other
                            self.speak(chunk, flush=not spoke_any)
                            spoke_any = True
            if sentence_buf.strip():
                self.speak(sentence_buf.strip(), flush=not spoke_any)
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

        # Anything about "my ..." (my hackathon, my resume, ...) is looked up in the user's notes first.
        personal = re.search(r"\b(?:my|mine|i saved|i told you|remembered?|notes?|resume)\b", low)
        if self._rag_engine is not None or personal:
            try:
                rag_reply = self.rag_engine.answer_query(user_text)
            except Exception as exc:  # chromadb / embedding model missing: fall through to the LLM
                log_boot(f"RAG lookup failed: {exc}")
                rag_reply = None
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
                    "options": {"num_ctx": LLM_NUM_CTX, "num_predict": 120, "temperature": 0.3},
                },
                timeout=15,
            ).json()
            return str(res.get("response", "")).strip() or "I did not get a response."
        except Exception as exc:
            return f"Local LLM error: {exc}"

    def _handle_shutdown_flow(self, low: str) -> str | None:
        """Two-step shutdown: ask -> 'confirm' -> 10s grace -> 'cancel' aborts."""
        now = time.time()

        if self._shutdown_started_at and now - self._shutdown_started_at < 10.0:
            if re.search(r"\b(cancel|abort|stop|no)\b", low):
                subprocess.run(["shutdown", "/a"], check=False, capture_output=True)
                self._shutdown_started_at = 0.0
                return "Shutdown cancelled."

        if self._shutdown_asked_at and now - self._shutdown_asked_at < CONFIRM_WINDOW_SEC:
            if re.search(r"\bconfirm\b", low):
                self._shutdown_asked_at = 0.0
                self._shutdown_started_at = now
                subprocess.run(["shutdown", "/s", "/t", "10"], check=False, capture_output=True)
                return "Shutting down in 10 seconds. Say cancel to stop."
            self._shutdown_asked_at = 0.0
            return "Okay, shutdown cancelled."
        self._shutdown_asked_at = 0.0
        return None

    def process_command(self, transcript: str, speak_streamed: bool = False) -> str:
        """Run one command; never let an error kill the listening loop."""
        try:
            return self._process_command_inner(transcript, speak_streamed)
        except pyautogui.FailSafeException:
            msg = "Stopped. The mouse hit a screen corner."
        except Exception as exc:  # Ollama down, UI Automation error, bad plan, ...
            print(f"[CHITTI] Command failed: {exc!r}", flush=True)
            msg = "Sorry, that command failed."
        self._set_hud_state("Listening", "Ready — Say 'Chitti'")
        try:
            self.speak(msg)
        except Exception:
            pass
        return msg

    def _process_command_inner(self, transcript: str, speak_streamed: bool = False) -> str:
        text = transcript.strip()
        if not text:
            return ""
        t_cmd = time.perf_counter()
        log_boot(f"[USER]: {text}")

        # 1) instant regex shortcuts  2) multi-step action agent  3) Q&A (only if it was not an action)
        direct_reply = self._try_instant_fastpath(text)
        if direct_reply is None:
            direct_reply = self._try_action_agent(text)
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

    # ------------------------------------------------------------------------------
    # MICROPHONE: one always-open stream, adaptive threshold, pre-roll, clean audio
    # ------------------------------------------------------------------------------
    def _mic_callback(self, indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        if self.tts.is_busy():
            return  # never listen to our own voice
        try:
            self._mic_q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            pass

    def _ensure_mic(self) -> None:
        if self._mic_stream is not None:
            return
        last_exc: Exception | None = None
        for device in (MIC_DEVICE_INDEX, None):  # None = Windows default microphone
            try:
                stream = sd.InputStream(
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                    blocksize=BLOCK_SIZE,
                    device=device,
                    callback=self._mic_callback,
                )
                stream.start()
                self._mic_stream = stream
                log_boot(f"Microphone open (device={device}).")
                return
            except Exception as exc:
                last_exc = exc
                log_boot(f"Microphone device {device} failed: {exc}")
        raise RuntimeError(f"No usable microphone: {last_exc}")

    def _close_mic(self) -> None:
        stream, self._mic_stream = self._mic_stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def _drain_mic(self) -> None:
        while True:
            try:
                self._mic_q.get_nowait()
            except queue.Empty:
                break
        self._preroll.clear()

    def _next_block(self, timeout: float = 1.0) -> np.ndarray | None:
        try:
            return self._mic_q.get(timeout=timeout)
        except queue.Empty:
            stream = self._mic_stream
            if stream is not None and not getattr(stream, "active", True):
                # device was unplugged / laptop woke from sleep: reopen on the next call
                self._close_mic()
                self._ensure_mic()
            return None

    def _speech_threshold(self) -> float:
        return max(MIN_SPEECH_RMS, self._noise_floor * NOISE_MULT)

    def _record_utterance(self, idle_timeout: float, silence_limit: float, max_speech: float) -> np.ndarray | None:
        """Wait up to idle_timeout for speech, then record until silence_limit of quiet.
        The 5 s cap of the old version is gone: only waiting for speech to START is limited."""
        self._ensure_mic()
        if self.tts.is_busy():
            self.tts.wait_idle()
            self._drain_mic()  # drop whatever the mic caught around our own voice

        pre = self._preroll
        frames: list[np.ndarray] = []
        started = False
        onset = 0
        silent = 0.0
        speech_blocks = 0
        t0 = time.monotonic()

        while True:
            blk = self._next_block()
            if blk is None:
                if started:
                    break
                if time.monotonic() - t0 >= idle_timeout:
                    return None
                continue

            rms = float(np.sqrt(np.mean(blk * blk)))
            thr = self._speech_threshold()

            if not started:
                pre.append(blk)
                if rms >= thr:
                    onset += 1
                    if onset >= ONSET_BLOCKS:
                        started = True
                        frames = list(pre)  # includes up to 0.6 s BEFORE the speech was noticed
                        pre.clear()
                        speech_blocks = onset
                        continue
                else:
                    onset = 0
                    # Track room noise: follows drops quickly, rises slowly so speech cannot drag it up.
                    rate = 0.05 if rms < self._noise_floor else 0.005
                    self._noise_floor = min(0.006, max(0.0003, self._noise_floor + rate * (rms - self._noise_floor)))
                if time.monotonic() - t0 >= idle_timeout:
                    return None
                continue

            frames.append(blk)
            if rms >= thr * 0.6:  # hysteresis: stay "in speech" a little below the start threshold
                silent = 0.0
                speech_blocks += 1
            else:
                silent += BLOCK_SEC
                if silent >= silence_limit:
                    break
            if len(frames) * BLOCK_SEC >= max_speech:
                break

        if speech_blocks < MIN_SPEECH_BLOCKS:
            return None
        trim = int(max(0.0, silent - 0.25) / BLOCK_SEC)  # keep a 0.25 s tail, drop the rest of the quiet
        if trim:
            frames = frames[:-trim]
        return np.concatenate(frames)

    @staticmethod
    def _prepare_audio(audio: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Remove DC offset + low rumble, then peak-normalise so normal-volume speech reaches
        Whisper at a healthy level (the Realtek array is quiet). Returns (audio, peak_before, gain)."""
        audio = audio.astype(np.float32, copy=False)
        audio = audio - float(np.mean(audio))
        spec = np.fft.rfft(audio)
        freqs = np.fft.rfftfreq(audio.size, 1.0 / SAMPLE_RATE)
        spec[freqs < HIGHPASS_HZ] = 0
        audio = np.fft.irfft(spec, n=audio.size).astype(np.float32)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        gain = 1.0
        if peak > 1e-4:
            gain = min(TARGET_PEAK / peak, MAX_GAIN)
            audio = np.clip(audio * gain, -1.0, 1.0)
        return audio, peak, gain

    def _transcribe(self, audio: np.ndarray) -> str:
        kwargs: dict[str, Any] = dict(
            language="en",
            beam_size=5,
            temperature=[0.0, 0.2, 0.4],
            condition_on_previous_text=False,
            vad_filter=True,
            vad_parameters=dict(threshold=0.35, min_silence_duration_ms=700, speech_pad_ms=400),
            initial_prompt=WHISPER_PROMPT,
            without_timestamps=True,
            hotwords="Chitti",
        )
        kwargs = {k: v for k, v in kwargs.items() if k in self._whisper_params}
        segments, _ = self.whisper.transcribe(audio, **kwargs)
        parts: list[str] = []
        for seg in segments:
            # Skip segments Whisper itself is unsure contain speech (typical hallucinations).
            if getattr(seg, "no_speech_prob", 0.0) > 0.7 and getattr(seg, "avg_logprob", 0.0) < -1.0:
                continue
            parts.append(seg.text.strip())
        return " ".join(p for p in parts if p).strip()

    def _listen_utterance(self, max_seconds: float = 5.0, silence_limit: float = 0.85, max_speech: float = 20.0) -> str:
        """max_seconds = how long to wait for speech to START; max_speech = cap on the speech itself."""
        raw = self._record_utterance(max_seconds, silence_limit, max_speech)
        if raw is None:
            return ""
        audio, peak, gain = self._prepare_audio(raw)
        t0 = time.perf_counter()
        try:
            text = self._transcribe(audio)
        except Exception as exc:
            log_boot(f"Transcription error: {exc!r}")
            return ""
        text = normalize_transcript(text)
        log_boot(
            f"[MIC] {raw.size / SAMPLE_RATE:.1f}s peak={peak:.4f} gain=x{gain:.1f} "
            f"floor={self._noise_floor:.4f} thr={self._speech_threshold():.4f} "
            f"| whisper {time.perf_counter() - t0:.2f}s ({self.whisper_name})"
        )
        # Whisper invents these on near-silence; they would otherwise trigger commands.
        if text.lower().strip(" .!?,") in WHISPER_HALLUCINATIONS:
            return ""
        if text:
            log_boot(f"[HEARD]: {text}")
        return text

    # ------------------------------------------------------------------------------
    # WAKE / STANDBY STATE MACHINE
    # ------------------------------------------------------------------------------
    def _run_command(self, cmd: str) -> None:
        self.process_command(cmd, speak_streamed=True)
        self.tts.wait_idle()  # the follow-up window starts when the reply has been spoken
        self.active_until = time.time() + ACTIVE_WINDOW_SEC

    def _go_standby(self) -> None:
        self.active_until = 0.0
        self.speak("Okay, standing by.")

    def _loop_once(self) -> None:
        heard = self._listen_utterance(max_seconds=5.0, silence_limit=0.85)
        if not heard:
            return
        woke, cmd = split_wake(heard)
        active = time.time() < self.active_until

        if woke:
            if is_sleep_phrase(cmd):
                self._go_standby()
                return
            if not cmd:  # just "Chitti"
                self.active_until = time.time() + ACTIVE_WINDOW_SEC
                self.speak("Yes?")
                cmd = self._listen_utterance(max_seconds=6.0, silence_limit=0.85)
                _, cmd = split_wake(cmd) if cmd else (False, "")  # tolerate "Chitti ... Chitti open X"
                if not cmd:
                    return
            self._run_command(cmd)
        elif active:
            # Follow-up: no "Chitti" needed while the window is open.
            if is_sleep_phrase(heard):
                self._go_standby()
            elif len(heard.strip(" ,.!?")) >= 2:
                self._run_command(heard)
        elif STANDBY_DIRECT_COMMANDS and looks_like_direct_command(heard):
            self._run_command(heard)
        else:
            log_boot(f"[IGNORED - say 'Chitti' first]: {heard}")

    def run_forever(self) -> None:
        self._set_hud_state("Listening", "Ready — Say 'Chitti'")
        self.speak("Chitti online.")
        while True:
            try:
                self._loop_once()
            except Exception as exc:  # a mic hiccup must never kill the assistant
                log_boot(f"Listen loop error: {exc!r}")
                self._close_mic()
                time.sleep(1.0)


if __name__ == "__main__":
    if sys.stdout is None or sys.stderr is None:  # pythonw has no console: keep a log
        _log = open(PID_FILE.with_name("chitti.log"), "a", buffering=1, encoding="utf-8")
        sys.stdout = sys.stderr = _log
    try:
        PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    except Exception:
        pass
    try:
        assistant = ChittiVoiceAssistant()
        assistant.run_forever()
    except Exception as fatal_exc:
        log_boot(f"FATAL CRASH: {fatal_exc}")
        raise