import os
import time
import base64
import threading
import urllib.request
import logging
from typing import Callable, Optional

import cv2
import numpy as np
import pyautogui
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

logger = logging.getLogger("ChittiFingerCursor")

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.0

HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


class ChittiGestureController:
    """Zero-slip one-hand fingertip cursor:
    - Index finger up (thumb tucked): Move cursor
    - Thumb popped out sideways (L-pose): Left click (1x)
    - Pinky finger raised (Index + Pinky up): Right click (1x)
    - Index + Middle raised: 4-way scroll
    - Closed fist (1.0s): Close active window
    """

    def __init__(
        self,
        camera_index: int = 0,
        on_close_app: Optional[Callable[[], str]] = None,
        show_preview: bool = True,
    ):
        self.camera_index = camera_index
        self.on_close_app = on_close_app
        self.show_preview = show_preview
        self.running = False
        self._thread: Optional[threading.Thread] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_lock = threading.Lock()

        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        self.models_dir = os.path.join(root_dir, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        self.hand_model_path = os.path.join(self.models_dir, "hand_landmarker.task")

        self.screen_w, self.screen_h = pyautogui.size()
        self.smooth_x = self.screen_w / 2.0
        self.smooth_y = self.screen_h / 2.0
        self.box_x_min = 0.14
        self.box_x_max = 0.86
        self.box_y_min = 0.14
        self.box_y_max = 0.86

        # Single-click edge triggers so clicks never repeat accidentally
        self._left_clicked_state = False
        self._right_clicked_state = False
        self._prev_scroll_x: Optional[float] = None
        self._prev_scroll_y: Optional[float] = None
        self._fist_start_time: Optional[float] = None
        self._fist_triggered = False

    def _ensure_models(self) -> None:
        if not os.path.exists(self.hand_model_path):
            logger.info("Downloading MediaPipe hand_landmarker.task...")
            urllib.request.urlretrieve(HAND_MODEL_URL, self.hand_model_path)

    def start(self) -> str:
        if self.running:
            return "Camera cursor is already on."
        self._ensure_models()
        self.running = True
        self._thread = threading.Thread(target=self._vision_loop, daemon=True)
        self._thread.start()
        logger.info("Fingertip camera cursor thread started.")
        return (
            "Camera cursor is on. Point your index finger with thumb tucked in to move. "
            "Pop your thumb out to left click, raise your pinky finger to right click, "
            "and use index plus middle finger to scroll."
        )

    def stop(self) -> str:
        if not self.running:
            return "Camera cursor is already off."
        self.running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        with self._frame_lock:
            self._latest_frame = None
        logger.info("Camera cursor stopped.")
        return "Camera cursor turned off."

    def capture_snapshot_b64(self) -> str:
        """Captures a single JPEG frame (from active stream or quick capture) as base64."""
        frame: Optional[np.ndarray] = None
        with self._frame_lock:
            if self.running and self._latest_frame is not None:
                frame = self._latest_frame.copy()

        if frame is None:
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(self.camera_index)
            if not cap.isOpened():
                return ""
            for _ in range(5):
                cap.read()
            ret, captured = cap.read()
            cap.release()
            if not ret or captured is None:
                return ""
            frame = captured

        h, w = frame.shape[:2]
        if max(h, w) > 1024:
            scale = 1024.0 / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return ""
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _move_cursor_to_fingertip(self, index_tip) -> None:
        raw_x = 1.0 - float(index_tip.x)
        raw_y = float(index_tip.y)

        norm_x = (raw_x - self.box_x_min) / (self.box_x_max - self.box_x_min)
        norm_y = (raw_y - self.box_y_min) / (self.box_y_max - self.box_y_min)

        norm_x = max(0.0, min(1.0, norm_x))
        norm_y = max(0.0, min(1.0, norm_y))

        target_x = norm_x * (self.screen_w - 1.0)
        target_y = norm_y * (self.screen_h - 1.0)

        dist = ((target_x - self.smooth_x) ** 2 + (target_y - self.smooth_y) ** 2) ** 0.5
        if dist < 3.0:
            return
        alpha = 0.72 if dist > 60.0 else 0.45

        self.smooth_x = alpha * target_x + (1.0 - alpha) * self.smooth_x
        self.smooth_y = alpha * target_y + (1.0 - alpha) * self.smooth_y
        pyautogui.moveTo(int(self.smooth_x), int(self.smooth_y))

    def _process_hands(self, hand_result, preview_img: Optional[np.ndarray] = None) -> str:
        if not hand_result or not hand_result.hand_landmarks:
            self._left_clicked_state = False
            self._right_clicked_state = False
            self._prev_scroll_x = None
            self._prev_scroll_y = None
            self._fist_start_time = None
            self._fist_triggered = False
            return "Show hand in box"

        lm = hand_result.hand_landmarks[0]
        thumb_tip = lm[4]
        thumb_ip = lm[3]
        index_mcp = lm[5]
        index_tip = lm[8]
        index_pip = lm[6]
        middle_tip = lm[12]
        middle_pip = lm[10]
        ring_tip = lm[16]
        ring_pip = lm[14]
        pinky_tip = lm[20]
        pinky_pip = lm[18]
        pinky_mcp = lm[17]

        if preview_img is not None:
            ph, pw = preview_img.shape[:2]
            fx = int((1.0 - float(index_tip.x)) * pw)
            fy = int(float(index_tip.y) * ph)
            cv2.circle(preview_img, (fx, fy), 7, (0, 255, 0), -1)

        index_up = index_tip.y < index_pip.y
        middle_up = middle_tip.y < middle_pip.y
        ring_up = ring_tip.y < ring_pip.y
        pinky_up = pinky_tip.y < pinky_pip.y

        # Measure horizontal thumb extension away from palm/index base (works for both left & right hand)
        palm_width = max(0.05, abs(index_mcp.x - pinky_mcp.x))
        thumb_out_dist = abs(thumb_tip.x - index_mcp.x)
        thumb_extended = (thumb_out_dist > palm_width * 0.85) and (abs(thumb_tip.x - thumb_ip.x) > 0.02)

        # 1. Closed fist held 1.0s -> close active app
        if not index_up and not middle_up and not ring_up and not pinky_up:
            now = time.time()
            if self._fist_start_time is None:
                self._fist_start_time = now
            elif (now - self._fist_start_time) >= 1.0 and not self._fist_triggered:
                self._fist_triggered = True
                if self.on_close_app:
                    self.on_close_app()
                else:
                    pyautogui.hotkey("alt", "f4")
            return "Fist: Close App"
        else:
            self._fist_start_time = None
            self._fist_triggered = False

        # 2. Two-finger 4-way scroll (Index + Middle raised, Ring + Pinky down)
        if index_up and middle_up and not ring_up and not pinky_up:
            self._left_clicked_state = False
            self._right_clicked_state = False
            cx = 1.0 - float(index_tip.x)
            cy = float(index_tip.y)
            if self._prev_scroll_x is not None and self._prev_scroll_y is not None:
                diff_x = cx - self._prev_scroll_x
                diff_y = cy - self._prev_scroll_y
                if abs(diff_y) > 0.008:
                    pyautogui.scroll(int(-diff_y * 3200))
                if abs(diff_x) > 0.012:
                    pyautogui.hscroll(int(diff_x * 3200))
            self._prev_scroll_x = cx
            self._prev_scroll_y = cy
            return "2 Fingers: Scroll"
        else:
            self._prev_scroll_x = None
            self._prev_scroll_y = None

        # 3. Pinky raised with Index (Rock-on pose) -> Single Right Click (cursor stays frozen!)
        if index_up and pinky_up and not middle_up and not ring_up:
            if not self._right_clicked_state:
                pyautogui.rightClick()
                self._right_clicked_state = True
            return "Pinky Up: RIGHT CLICK"
        else:
            self._right_clicked_state = False

        # 4. Thumb popped out sideways (L-shape pose) -> Single Left Click (cursor stays frozen!)
        if index_up and thumb_extended and not middle_up and not ring_up and not pinky_up:
            if not self._left_clicked_state:
                pyautogui.click(button="left")
                self._left_clicked_state = True
            return "Thumb Out: LEFT CLICK"
        else:
            self._left_clicked_state = False

        # 5. Index finger pointing (thumb tucked in) -> Move cursor smoothly
        if index_up and not middle_up:
            self._move_cursor_to_fingertip(index_tip)
            return "Moving Cursor"

        return "Hand Ready"

    def _vision_loop(self) -> None:
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            logger.error("Webcam failed to open.")
            self.running = False
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        hand_opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=self.hand_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.55,
            min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.55,
        )

        win_name = "CHITTI Hand Cursor"
        start_ms = int(time.time() * 1000)
        try:
            with mp_vision.HandLandmarker.create_from_options(hand_opts) as hand_lm:
                while self.running:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        time.sleep(0.005)
                        continue

                    with self._frame_lock:
                        self._latest_frame = frame

                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    ts_ms = max(1, int(time.time() * 1000) - start_ms)

                    hand_res = hand_lm.detect_for_video(mp_img, ts_ms)

                    preview = None
                    if self.show_preview:
                        preview = cv2.flip(cv2.resize(frame, (280, 210)), 1)
                        x1, y1 = int(self.box_x_min * 280), int(self.box_y_min * 210)
                        x2, y2 = int(self.box_x_max * 280), int(self.box_y_max * 210)
                        cv2.rectangle(preview, (x1, y1), (x2, y2), (255, 200, 0), 1)

                    status = self._process_hands(hand_res, preview)

                    if preview is not None:
                        cv2.putText(preview, status, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2)
                        cv2.imshow(win_name, preview)
                        cv2.waitKey(1)

                    time.sleep(0.001)
        except Exception as e:
            logger.error(f"Vision loop error: {e}")
        finally:
            cap.release()
            if self.show_preview:
                try:
                    cv2.destroyWindow(win_name)
                except Exception:
                    pass
            logger.info("Webcam cleanly released.")