import base64
from io import BytesIO
import cv2  # type: ignore
import mss
import requests
from PIL import Image


class ChittiVisionQA:
    def __init__(
        self,
        ollama_url: str = "http://localhost:11434",
        vision_model: str = "qwen3-vl:4b",
    ) -> None:
        self.ollama_url = ollama_url.rstrip("/")
        self.vision_model = vision_model

    def _encode_pil_image(self, img: Image.Image, max_width: int = 1280) -> str:
        if img.width > max_width:
            ratio = max_width / float(img.width)
            new_height = int(img.height * ratio)
            img = img.resize((max_width, new_height))
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=75)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def _ask_vlm(self, b64_image: str, question: str) -> str:
        prompt = (
            "You are CHITTI, a fast desktop vision assistant. "
            "Answer the user's question clearly and concisely in 1-3 short sentences based ONLY on the image.\n"
            f"User question: {question}"
        )
        try:
            res = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.vision_model,
                    "prompt": prompt,
                    "images": [b64_image],
                    "stream": False,
                    "keep_alive": -1,
                    "options": {"num_ctx": 2048, "temperature": 0.2},
                },
                timeout=20,
            ).json()
            return str(res.get("response", "")).strip() or "I could not analyze the visual."
        except Exception as exc:
            return f"Vision error: {exc}"

    def describe_screen(self, question: str = "What is currently on my screen?") -> str:
        """Captures the primary monitor via mss and answers a question about it."""
        with mss.mss() as sct:
            mon = sct.monitors[1]
            shot = sct.grab(mon)
            img = Image.frombytes("RGB", shot.size, shot.rgb)
        b64 = self._encode_pil_image(img)
        return self._ask_vlm(b64, question)

    def describe_webcam(self, question: str = "What is in front of the camera?") -> str:
        """Grabs one webcam frame and immediately releases the device."""
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            return "Webcam is unavailable or currently in use."
        try:
            # Warm up 2 frames so auto-exposure adjusts
            ok, frame = False, None
            for _ in range(3):
                ok, frame = cap.read()
            if not ok or frame is None:
                return "Failed to capture a frame from the webcam."
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
        finally:
            cap.release()

        b64 = self._encode_pil_image(img, max_width=960)
        return self._ask_vlm(b64, question)