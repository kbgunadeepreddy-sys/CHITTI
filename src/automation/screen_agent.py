import time
import json
import base64
from io import BytesIO
from typing import Any
import mss
import pyautogui
import requests
from PIL import Image
from pywinauto import Desktop  # type: ignore

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.08


class ChittiScreenAgent:
    def __init__(self, ollama_url: str = "http://localhost:11434", vision_model: str = "qwen3-vl:4b") -> None:
        self.ollama_url = ollama_url
        self.vision_model = vision_model

    def press_keys(self, keys: list[str]) -> None:
        if len(keys) == 1:
            pyautogui.press(keys[0].lower())
        else:
            pyautogui.hotkey(*[k.lower() for k in keys])

    def mouse_action(
        self,
        action: str,
        x: int | None = None,
        y: int | None = None,
        to_x: int | None = None,
        to_y: int | None = None,
        direction: str = "down",
        amount: int = 500,
    ) -> None:
        if action == "move" and x is not None and y is not None:
            pyautogui.moveTo(x, y, duration=0.2)
        elif action == "click":
            if x is not None and y is not None:
                pyautogui.click(x, y)
            else:
                pyautogui.click()
        elif action == "double_click":
            if x is not None and y is not None:
                pyautogui.doubleClick(x, y)
            else:
                pyautogui.doubleClick()
        elif action == "right_click":
            if x is not None and y is not None:
                pyautogui.rightClick(x, y)
            else:
                pyautogui.rightClick()
        elif action == "drag" and x is not None and y is not None and to_x is not None and to_y is not None:
            pyautogui.moveTo(x, y, duration=0.15)
            pyautogui.dragTo(to_x, to_y, duration=0.35, button="left")
        elif action == "scroll":
            val = amount if direction == "up" else -amount
            pyautogui.scroll(val)

    def click_target(self, target_name: str) -> str:
        try:
            win: Any = Desktop(backend="uia").top_window()
            ctrl = win.child_window(title_re=f".*{target_name}.*", found_index=0)
            if ctrl.exists(timeout=0.5):
                ctrl.click_input()
                return f"Clicked '{target_name}' via UI tree."
        except Exception:
            pass

        coords = self._locate_on_screen(target_name)
        if coords is not None:
            pyautogui.click(coords[0], coords[1])
            return f"Clicked '{target_name}' at {coords}."
        return f"Could not find '{target_name}' on screen."

    def drag_target(self, source_name: str, dest_name: str) -> str:
        src = self._locate_on_screen(source_name)
        dst = self._locate_on_screen(dest_name)
        if src is not None and dst is not None:
            self.mouse_action("drag", src[0], src[1], dst[0], dst[1])
            return f"Dragged '{source_name}' to '{dest_name}'."
        return "Could not locate source or destination on screen."

    def _locate_on_screen(self, label: str) -> tuple[int, int] | None:
        with mss.mss() as sct:
            mon = sct.monitors[1]
            shot = sct.grab(mon)
            img = Image.frombytes("RGB", shot.size, shot.rgb)
            w, h = img.size
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=75)
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        prompt = (
            f"Find the exact center of '{label}' on this screen. "
            f'Return ONLY JSON with normalized 0-1000 coordinates: {{"x": 500, "y": 300}}.'
        )
        try:
            res = requests.post(
                f"{self.ollama_url}/api/generate",
                json={"model": self.vision_model, "prompt": prompt, "images": [b64], "format": "json", "stream": False},
                timeout=15,
            ).json()
            data = json.loads(res["response"])
            px = int((float(data["x"]) / 1000.0) * w)
            py = int((float(data["y"]) / 1000.0) * h)
            return (px, py)
        except Exception:
            return None

    def run_plan(self, steps: list[dict[str, Any]]) -> str:
        logs: list[str] = []
        for step in steps:
            op = step.get("op")
            if op == "keys":
                self.press_keys(step["keys"])
                logs.append(f"Keys {step['keys']}")
            elif op == "click_text":
                logs.append(self.click_target(step["target"]))
            elif op == "drag_text":
                logs.append(self.drag_target(step["from"], step["to"]))
            elif op == "mouse":
                self.mouse_action(**{k: v for k, v in step.items() if k != "op"})
                logs.append(f"Mouse {step.get('action')}")
            elif op == "wait":
                time.sleep(float(step.get("sec", 0.5)))
        return " | ".join(logs)