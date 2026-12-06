import base64
import io
import re
import urllib.parse
import webbrowser
import logging
from typing import Optional

import mss
from PIL import Image
import requests

logger = logging.getLogger("ChittiMultimodalAnalyst")


class ChittiMultimodalAnalyst:
    """Local multimodal vision analyst powered by Ollama qwen3-vl:4b."""

    def __init__(
        self,
        ollama_url: str = "http://127.0.0.1:11434/api/chat",
        vision_model: str = "qwen3-vl:4b",
    ):
        self.ollama_url = ollama_url
        self.vision_model = vision_model

    def _ask_vlm(self, image_b64: str, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.vision_model,
            "messages": [
                {"role": "system", "content": "/no_think\n" + system_prompt},
                {
                    "role": "user",
                    "content": user_prompt,
                    "images": [image_b64],
                },
            ],
            "stream": False,
            "think": False,
            "keep_alive": -1,
            "options": {
                "temperature": 0.2,
                "num_predict": 450,
            },
        }
        try:
            resp = requests.post(self.ollama_url, json=payload, timeout=45)
            resp.raise_for_status()
            data = resp.json()
            msg = data.get("message", {})
            raw = (msg.get("content") or "").strip()
            # Remove any <think>...</think> blocks if emitted
            cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
            if not cleaned and msg.get("thinking"):
                # Fallback if model put output in thinking field
                cleaned = msg.get("thinking", "").strip().splitlines()[-1]
            return cleaned
        except Exception as e:
            logger.error(f"Vision model request failed: {e}")
            return ""

    def capture_screen_b64(self) -> str:
        """Captures the primary monitor screenshot and encodes it as base64 JPEG."""
        try:
            with mss.mss() as sct:
                monitor = sct.monitors[1]
                shot = sct.grab(monitor)
                img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
                if max(img.size) > 1280:
                    img.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=85)
                return base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception as e:
            logger.error(f"Screen capture failed: {e}")
            return ""

    def analyze_camera_view(
        self,
        image_b64: str,
        user_question: str,
        open_research: bool = False,
    ) -> str:
        """Identifies objects, books, or handwritten equations shown to the webcam."""
        if not image_b64:
            return "I could not access the webcam right now. Please make sure no other app is blocking the camera."

        sys_prompt = (
            "You are CHITTI, a helpful, natural personal AI assistant. "
            "Look carefully at the webcam image the user is showing you. "
            "Identify the main object, text, or equation clearly, explain what it is and how it is used (or solve/summarize the equation), "
            "and answer the user's question in 2 to 4 clear, natural spoken sentences. "
            "If the user spoke in Telugu or Tenglish, reply in simple Romanized Tenglish using A-Z letters; otherwise reply in clear English."
        )
        answer = self._ask_vlm(
            image_b64,
            sys_prompt,
            f"User is showing this to the webcam and asking: {user_question}",
        )
        if not answer:
            return "I captured the camera frame, but the vision model took too long. Please hold the object steady and ask again."

        if open_research:
            query = urllib.parse.quote(answer[:80])
            webbrowser.open(f"https://www.google.com/search?q={query}")

        return answer

    def summarize_screen(self, user_question: Optional[str] = None) -> str:
        """Captures the current laptop screen and explains or summarizes what is visible."""
        screen_b64 = self.capture_screen_b64()
        if not screen_b64:
            return "I could not capture your screen right now."

        sys_prompt = (
            "You are CHITTI, a helpful personal AI assistant looking at the user's Windows laptop screen. "
            "Read the visible window, text, PDF, webpage, or code error and answer the user's question or summarize the key points clearly in 3 to 5 spoken sentences. "
            "If the user spoke in Telugu or Tenglish, reply in simple Romanized Tenglish using A-Z letters; otherwise reply in clear English."
        )
        prompt = user_question or "Summarize what is currently visible on my screen."
        answer = self._ask_vlm(screen_b64, sys_prompt, prompt)
        if not answer:
            return "I captured your screen, but could not generate a summary. Please try again."
        return answer