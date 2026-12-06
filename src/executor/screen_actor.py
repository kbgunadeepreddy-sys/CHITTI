import re
import json
import time
import base64
import logging
import difflib
from io import BytesIO
from typing import Optional, Tuple, List, Dict

import mss
import requests
import pyperclip
import pyautogui
from PIL import Image
from pywinauto import Desktop

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.04

logger = logging.getLogger("ChittiScreenActor")

# User profile facts used for automatic hands-free form filling
USER_FORM_PROFILE = {
    "name": "K.B Gunadeep Reddy",
    "first_name": "Gunadeep Reddy",
    "last_name": "K.B",
    "college": "Amity University, Hyderabad",
    "university": "Amity University, Hyderabad",
    "course": "B.Tech Computer Science and Engineering",
    "branch": "CSE",
    "year": "2nd Year (3rd Semester)",
    "city": "Hyderabad",
    "area": "Shamshabad, Hyderabad",
    "github": "https://github.com/kbgunadeepreddy",
}


class ChittiScreenActor:
    """
    Autonomous Hands-Free Windows OS Executor for CHITTI:
    - Executes any keyboard key or shortcut (Backspace, Enter, Tab, Alt+F4, Ctrl+S, etc.).
    - Auto-fills web/app forms using UIA + Vision.
    - Runs multi-step screen goals (e.g., Amazon search -> select product -> Add to Cart).
    """

    def __init__(self, ollama_url: str = "http://127.0.0.1:11434/api/generate", vision_model: str = "qwen3-vl:4b"):
        self.ollama_url = ollama_url
        self.vision_model = vision_model
        self.screen_w, self.screen_h = pyautogui.size()

    def _get_active_uia_window(self):
        windows = Desktop(backend="uia").windows(active_only=True, visible_only=True)
        return windows[0] if windows else None

    def _reliable_click(self, x: Optional[int] = None, y: Optional[int] = None) -> None:
        if x is not None and y is not None:
            pyautogui.moveTo(x, y, duration=0.28)
            time.sleep(0.06)
        pyautogui.mouseDown(button="left")
        time.sleep(0.04)
        pyautogui.mouseUp(button="left")

    def click_at_current_position(self) -> str:
        pos = pyautogui.position()
        self._reliable_click()
        return f"Clicked at ({pos.x}, {pos.y})"

    def press_keys(self, keys: List[str]) -> str:
        clean_keys = [k.strip().lower() for k in keys if k.strip()]
        if not clean_keys:
            return "No key specified"
        if len(clean_keys) == 1:
            pyautogui.press(clean_keys[0])
            return f"Pressed {clean_keys[0].upper()}"
        pyautogui.hotkey(*clean_keys)
        return f"Pressed {' + '.join(k.upper() for k in clean_keys)}"

    def type_verbatim(self, text: str, press_enter: bool = False) -> bool:
        if not text:
            return False
        try:
            pyperclip.copy(text)
            time.sleep(0.05)
            pyautogui.hotkey("ctrl", "v")
            if press_enter:
                time.sleep(0.06)
                pyautogui.press("enter")
            return True
        except Exception:
            pyautogui.write(text, interval=0.01)
            if press_enter:
                pyautogui.press("enter")
            return True

    def search_in_active_window(self, query: str) -> str:
        if not query:
            return "Nothing to search"

        box = self._find_search_input_box()
        if box:
            bx, by, label = box
            self._reliable_click(bx, by)
            time.sleep(0.10)
            pyautogui.hotkey("ctrl", "a")
            time.sleep(0.04)
            pyautogui.press("backspace")
            time.sleep(0.04)
            self.type_verbatim(query, press_enter=True)
            return f"Searched '{query}' in {label}"

        pyautogui.press("/")
        time.sleep(0.12)
        pyautogui.hotkey("ctrl", "a")
        pyautogui.press("backspace")
        self.type_verbatim(query, press_enter=True)
        return f"Searched '{query}'"

    def _find_search_input_box(self) -> Optional[Tuple[int, int, str]]:
        try:
            win = self._get_active_uia_window()
            if win is None:
                return None

            best_score = 0.0
            best_box = None

            for ctrl in win.descendants():
                try:
                    ctype = ctrl.element_info.control_type
                    if ctype not in {"Edit", "ComboBox"}:
                        continue
                    label = (ctrl.window_text() or "").strip()
                    label_lower = label.lower()

                    is_address_bar = any(w in label_lower for w in ["address and search", "search or enter web address"])
                    score = 0.5 if is_address_bar else 0.75
                    if "search" in label_lower:
                        score += 0.25

                    rect = ctrl.rectangle()
                    if rect.width() > 80 and rect.height() > 10 and rect.top < (self.screen_h * 0.45):
                        if score > best_score:
                            cx = (rect.left + rect.right) // 2
                            cy = (rect.top + rect.bottom) // 2
                            best_score = score
                            best_box = (cx, cy, label or "Search box")
                except Exception:
                    continue

            return best_box
        except Exception:
            return None

    def auto_fill_form(self, extra_data: Optional[Dict[str, str]] = None) -> str:
        """Scans visible form inputs (Edit/ComboBox) on screen and fills matching fields automatically."""
        profile = dict(USER_FORM_PROFILE)
        if extra_data:
            profile.update({k.lower(): v for k, v in extra_data.items()})

        win = self._get_active_uia_window()
        if win is None:
            return "No active window found to fill form."

        filled_count = 0
        for ctrl in win.descendants():
            try:
                if ctrl.element_info.control_type not in {"Edit", "ComboBox"}:
                    continue
                label = (ctrl.window_text() or "").strip().lower()
                if not label or "search" in label or "address" in label:
                    continue

                rect = ctrl.rectangle()
                if rect.width() < 40 or rect.height() < 10:
                    continue

                value_to_fill = None
                for key, val in profile.items():
                    if key in label:
                        value_to_fill = val
                        break

                if value_to_fill:
                    cx = (rect.left + rect.right) // 2
                    cy = (rect.top + rect.bottom) // 2
                    self._reliable_click(cx, cy)
                    time.sleep(0.06)
                    pyautogui.hotkey("ctrl", "a")
                    self.type_verbatim(value_to_fill, press_enter=False)
                    filled_count += 1
            except Exception:
                continue

        if filled_count > 0:
            return f"Filled {filled_count} form fields automatically."
        return "Could not detect matching form fields automatically. Tell me the field name and value to type."

    def _capture_screen_b64(self) -> str:
        with mss.mss() as sct:
            raw = sct.grab(sct.monitors[1])
            img = BytesIO()
            pil_img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
            pil_img.thumbnail((1280, 720))
            pil_img.save(img, format="JPEG", quality=80)
            return base64.b64encode(img.getvalue()).decode("utf-8")

    def execute_autonomous_goal(self, goal: str, max_steps: int = 5) -> str:
        """
        Multi-step Vision-Action Loop:
        Watches the screen after every step and clicks/types/scrolls until the user's goal
        (e.g. 'add a backpack to cart on Amazon') is completed.
        """
        for step in range(1, max_steps + 1):
            b64_img = self._capture_screen_b64()
            prompt = (
                f"Goal: {goal}\n"
                f"Step {step}/{max_steps}. Look at the current screen and decide the single next UI action.\n"
                "Reply ONLY with valid JSON in one of these formats:\n"
                '{"done": true, "summary": "Added backpack to cart"}\n'
                '{"done": false, "action": "click", "x": 500, "y": 400, "note": "Clicking first backpack"}\n'
                '{"done": false, "action": "type", "x": 450, "y": 120, "text": "backpack", "enter": true}\n'
                '{"done": false, "action": "scroll", "amount": -600}\n'
                "Coordinates x and y MUST be normalized integers from 0 to 1000."
            )
            try:
                resp = requests.post(
                    self.ollama_url,
                    json={
                        "model": self.vision_model,
                        "prompt": prompt,
                        "images": [b64_img],
                        "stream": False,
                        "keep_alive": -1,
                        "options": {"temperature": 0.0, "num_predict": 90}
                    },
                    timeout=25
                )
                raw = resp.json().get("response", "").strip()
                match = re.search(r"\{.*\}", raw, re.DOTALL)
                if not match:
                    break
                cmd = json.loads(match.group(0))
                if cmd.get("done"):
                    return cmd.get("summary", f"Completed: {goal}")

                act = cmd.get("action")
                if act == "click":
                    px = int((float(cmd["x"]) / 1000.0) * self.screen_w)
                    py = int((float(cmd["y"]) / 1000.0) * self.screen_h)
                    self._reliable_click(px, py)
                    time.sleep(2.2)
                elif act == "type":
                    px = int((float(cmd["x"]) / 1000.0) * self.screen_w)
                    py = int((float(cmd["y"]) / 1000.0) * self.screen_h)
                    self._reliable_click(px, py)
                    time.sleep(0.1)
                    pyautogui.hotkey("ctrl", "a")
                    self.type_verbatim(cmd.get("text", ""), press_enter=bool(cmd.get("enter", True)))
                    time.sleep(2.2)
                elif act == "scroll":
                    pyautogui.scroll(int(cmd.get("amount", -600)))
                    time.sleep(1.0)
            except Exception as e:
                logger.error(f"Autonomous vision step {step} failed: {e}")
                break

        return f"Finished executing steps for: {goal}"

    def close_active_app(self) -> str:
        try:
            win = self._get_active_uia_window()
            if win is not None:
                title = win.window_text()
                win_top = win.rectangle().top

                for ctrl in win.descendants(control_type="Button"):
                    name = (ctrl.window_text() or "").strip().lower()
                    if name in {"close", "close window", "exit"} or name.startswith("close "):
                        rect = ctrl.rectangle()
                        if rect.width() > 0 and (rect.top - win_top) < 90:
                            cx = (rect.left + rect.right) // 2
                            cy = (rect.top + rect.bottom) // 2
                            self._reliable_click(cx, cy)
                            return f"Closed {title}"

                win.close()
                return f"Closed {title}"
        except Exception:
            pass

        pyautogui.hotkey("alt", "f4")
        return "Closed active window"

    def click_button(self, target_name: str) -> str:
        target_clean = target_name.strip().lower()
        if not target_clean or target_clean in {"it", "here", "this", "that", "select"}:
            return self.click_at_current_position()

        if any(phrase in target_clean for phrase in ["into button", "close button", "x button", "cross button"]):
            return self.close_active_app()

        coords = self._find_uia_element_center(target_clean)
        if coords:
            x, y, matched_label = coords
            self._reliable_click(x, y)
            return f"Clicked {matched_label}"

        vision_coords = self._find_vision_coordinates(target_name)
        if vision_coords:
            vx, vy = vision_coords
            self._reliable_click(vx, vy)
            return f"Clicked {target_name}"

        return f"Could not locate '{target_name}' on screen"

    def _find_uia_element_center(self, target_lower: str) -> Optional[Tuple[int, int, str]]:
        try:
            win = self._get_active_uia_window()
            if win is None:
                return None

            clickable_types = {
                "Button", "Hyperlink", "MenuItem", "TabItem",
                "CheckBox", "RadioButton", "Edit", "ComboBox", "ListItem"
            }
            best_score = 0.0
            best_match = None

            for ctrl in win.descendants():
                try:
                    ctype = ctrl.element_info.control_type
                    if ctype not in clickable_types:
                        continue
                    label = (ctrl.window_text() or "").strip()
                    if not label:
                        continue

                    label_lower = label.lower()
                    if target_lower == label_lower:
                        score = 1.0
                    elif target_lower in label_lower:
                        score = 0.92
                    else:
                        score = difflib.SequenceMatcher(None, target_lower, label_lower).ratio()

                    if "search" in target_lower and ctype in {"Edit", "ComboBox"} and score >= 0.70:
                        score += 0.06

                    if score > best_score and score >= 0.70:
                        rect = ctrl.rectangle()
                        if rect.width() > 0 and rect.height() > 0:
                            cx = (rect.left + rect.right) // 2
                            cy = (rect.top + rect.bottom) // 2
                            best_score = score
                            best_match = (cx, cy, label)
                except Exception:
                    continue

            return best_match
        except Exception:
            return None

    def _find_vision_coordinates(self, target_name: str) -> Optional[Tuple[int, int]]:
        try:
            b64_img = self._capture_screen_b64()
            prompt = (
                f"Find the UI element '{target_name}' on this screen. "
                "Reply ONLY with two integers separated by a comma representing normalized coordinates "
                "from 0 to 1000 (x,y). Example: 512,340. If not visible, reply NONE."
            )

            resp = requests.post(
                self.ollama_url,
                json={
                    "model": self.vision_model,
                    "prompt": prompt,
                    "images": [b64_img],
                    "stream": False,
                    "keep_alive": -1,
                    "options": {"temperature": 0.0, "num_predict": 20}
                },
                timeout=20
            )
            answer = resp.json().get("response", "").strip()
            if "," in answer and "NONE" not in answer.upper():
                parts = [p.strip() for p in answer.split(",")[:2]]
                nx, ny = int(float(parts[0])), int(float(parts[1]))
                px = int((nx / 1000.0) * self.screen_w)
                py = int((ny / 1000.0) * self.screen_h)
                return (px, py)
        except Exception as e:
            logger.error(f"Vision fallback error: {e}")
        return None