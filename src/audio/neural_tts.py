import threading
from typing import Any
import pyttsx3  # type: ignore
import sounddevice as sd  # type: ignore

try:
    from kokoro import KPipeline  # type: ignore
except Exception:
    KPipeline = None  # type: ignore


class ChittiNeuralTTS:
    def __init__(self, voice: str = "bm_george", speed: float = 1.08) -> None:
        self.voice = voice
        self.speed = speed
        self._lock = threading.Lock()
        self.pipeline: Any = None
        self.fallback_tts: Any = None

        if KPipeline is not None:
            try:
                # 'b' = British English (JARVIS/Gemini-like), 'a' = American English
                self.pipeline = KPipeline(lang_code="b")
                print("[CHITTI] Kokoro-82M Neural TTS loaded.")
            except Exception as exc:
                print(f"[CHITTI] Kokoro init fallback to SAPI: {exc}")

        if self.pipeline is None:
            self.fallback_tts = pyttsx3.init()
            self.fallback_tts.setProperty("rate", 185)

    def speak(self, text: str) -> None:
        clean = " ".join(text.split())
        if not clean:
            return
        print(f"[CHITTI]: {clean}")

        with self._lock:
            if self.pipeline is not None:
                try:
                    generator = self.pipeline(clean, voice=self.voice, speed=self.speed)
                    for _, _, audio in generator:
                        sd.play(audio, samplerate=24000)
                        sd.wait()
                    return
                except Exception as exc:
                    print(f"[CHITTI] Kokoro playback error: {exc}")

            if self.fallback_tts is not None:
                try:
                    self.fallback_tts.say(clean)
                    self.fallback_tts.runAndWait()
                except Exception:
                    pass