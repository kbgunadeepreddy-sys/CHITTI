import base64
import hashlib
import io
import json
import time
from typing import Any

import mss
import numpy as np
import pyautogui
import requests
from PIL import Image

try:
    from pywinauto import Desktop  # type: ignore
except Exception:
    Desktop = None  # type: ignore

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05


def _screen_fingerprint() -> str:
    with mss.mss() as sct:
        raw = np.array(sct.grab(sct.monitors[1]))[::8, ::8, :3]
        return hashlib.md5(raw.tobytes()).hexdigest()


class ChittiScreenAgent:
    def __init__(self, ollama_url: str = "http://localhost:11434", vision_model: str = "qwen3-vl:4b") -> None:
        self.ollama_url = ollama_url
        self.vision_model = vision_model

    def press_keys(self, keys: list[str]) -> str:
        clean = [k.strip().lower() for k in keys if k.strip()]
        if not clean:
            return "No keys specified."
        if len(clean) == 1:
            pyautogui.press(clean[0])
        else:
            pyautogui.hotkey(*clean)
        return f"Pressed {' + '.join(clean).upper()}."

    def _find_uia_center(self, target: str) -> tuple[int, int] | None:
        if Desktop is None:
            return None
        needle = target.lower().strip()
        try:
            win = Desktop(backend="uia").active()
            for elem in win.descendants():
                name = (elem.window_text() or "").strip().lower()
                if needle and needle in name:
                    rect = elem.rectangle()
                    if rect.width() > 0 and rect.height() > 0:
                        return ((rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2)
        except Exception:
            pass
        return None

    def _find_vision_center(self, target: str) -> tuple[int, int] | None:
        with mss.mss() as sct:
            mon = sct.monitors[1]
            shot = sct.grab(mon)
            img = Image.frombytes("RGB", shot.size, shot.rgb)
            orig_w, orig_h = img.size

        resized = img.resize((1024, 576))
        buf = io.BytesIO()
        resized.save(buf, format="JPEG", quality=75)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        prompt = (
            f"Locate the UI button, icon, or label named '{target}' on this screen. "
            "Return ONLY valid JSON: {\"found\": true, \"x\": 0-1000, \"y\": 0-1000} "
            "(normalized 0..1000 coordinates) or {\"found\": false}."
        )
        try:
            res = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.vision_model,
                    "prompt": prompt,
                    "images": [b64],
                    "format": "json",
                    "stream": False,
                    "options": {"temperature": 0.0},
                },
                timeout=15,
            ).json()
            data = json.loads(res.get("response", "{}"))
            if data.get("found"):
                nx = max(0, min(1000, int(data.get("x", 0))))
                ny = max(0, min(1000, int(data.get("y", 0))))
                return (int(nx * orig_w / 1000), int(ny * orig_h / 1000))
        except Exception:
            pass
        return None

    def click_target(self, target: str, double: bool = False) -> str:
        coords = self._find_uia_center(target) or self._find_vision_center(target)
        if not coords:
            return f"Could not locate '{target}' on screen."
        pyautogui.moveTo(coords[0], coords[1], duration=0.12)
        if double:
            pyautogui.doubleClick()
        else:
            pyautogui.click()
        return f"Clicked '{target}' at {coords}."

    def drag_target(self, source_label: str, dest_label: str) -> str:
        src = self._find_uia_center(source_label) or self._find_vision_center(source_label)
        dst = self._find_uia_center(dest_label) or self._find_vision_center(dest_label)
        if not src or not dst:
            return f"Could not resolve drag endpoints '{source_label}' -> '{dest_label}'."
        pyautogui.moveTo(src[0], src[1], duration=0.12)
        pyautogui.dragTo(dst[0], dst[1], duration=0.35, button="left")
        return f"Dragged '{source_label}' to '{dest_label}'."

    def _execute_single_step(self, step: dict[str, Any]) -> str:
        op = str(step.get("op", "")).lower().strip()
        if op == "keys":
            return self.press_keys(list(step.get("keys", [])))
        if op == "click_text":
            return self.click_target(str(step.get("target", "")))
        if op == "drag_text":
            return self.drag_target(str(step.get("from", "")), str(step.get("to", "")))
        if op == "mouse":
            action = str(step.get("action", "click")).lower()
            amount = int(step.get("amount", 500))
            direction = str(step.get("direction", "down")).lower()
            if action == "double_click":
                pyautogui.doubleClick()
                return "Double-clicked."
            if action == "right_click":
                pyautogui.rightClick()
                return "Right-clicked."
            if action == "scroll":
                pyautogui.scroll(-abs(amount) if direction == "down" else abs(amount))
                return f"Scrolled {direction}."
            pyautogui.click()
            return "Clicked."
        if op == "wait":
            sec = max(0.05, min(5.0, float(step.get("sec", 0.3))))
            time.sleep(sec)
            return f"Waited {sec}s."
        return f"Skipped unknown op '{op}'."

    def run_plan(self, steps: list[dict[str, Any]]) -> str:
        results: list[str] = []
        for step in steps:
            op = str(step.get("op", "")).lower().strip()
            before = _screen_fingerprint()
            status = self._execute_single_step(step)
            time.sleep(0.35)
            after = _screen_fingerprint()

            # Self-correcting verification: retry once if screen stayed static
            if op in ("click_text", "keys") and before == after:
                time.sleep(0.4)
                status = self._execute_single_step(step) + " (verified retry)"
            results.append(status)
        return " | ".join(results)