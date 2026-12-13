import json
import subprocess
import sys
import tkinter as tk
from pathlib import Path

try:
    import keyboard  # type: ignore
except Exception:
    keyboard = None  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PID_FILE, STATUS_FILE

STATUS_COLORS = {
    "Starting": "#38bdf8",
    "Listening": "#22c55e",
    "Thinking": "#3b82f6",
    "Speaking": "#a855f7",
    "Executing": "#f59e0b",
    "Paused": "#ef4444",
    "Error": "#ef4444",
}


class ChittiHUDOverlay:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("CHITTI")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.94)
        self.root.configure(bg="#090d16")

        # Screen top-center position & compact pill size
        screen_w = self.root.winfo_screenwidth()
        w, h = 360, 56
        x = (screen_w - w) // 2
        self.root.geometry(f"{w}x{h}+{x}+14")

        self._drag_x = 0
        self._drag_y = 0

        # Outer sleek border frame
        card = tk.Frame(
            self.root,
            bg="#0f172a",
            highlightbackground="#38bdf8",
            highlightthickness=1,
        )
        card.pack(fill="both", expand=True)

        # Left side: Drag handle + Status dot & text
        left_box = tk.Frame(card, bg="#0f172a", cursor="fleur")
        left_box.pack(side="left", fill="both", expand=True, padx=(12, 6), pady=6)

        top_row = tk.Frame(left_box, bg="#0f172a")
        top_row.pack(fill="x")

        self.dot_label = tk.Label(
            top_row,
            text="●",
            font=("Segoe UI", 10, "bold"),
            fg="#38bdf8",
            bg="#0f172a",
        )
        self.dot_label.pack(side="left", padx=(0, 5))

        self.status_label = tk.Label(
            top_row,
            text="CHITTI • Starting",
            font=("Segoe UI", 9, "bold"),
            fg="#f8fafc",
            bg="#0f172a",
        )
        self.status_label.pack(side="left")

        self.detail_label = tk.Label(
            left_box,
            text="Booting engines...",
            font=("Segoe UI", 8),
            fg="#94a3b8",
            bg="#0f172a",
            anchor="w",
        )
        self.detail_label.pack(fill="x")

        # Right side: Compact Stop button
        self.stop_btn = tk.Button(
            card,
            text="Stop",
            font=("Segoe UI", 8, "bold"),
            fg="#ffffff",
            bg="#dc2626",
            activebackground="#b91c1c",
            activeforeground="#ffffff",
            relief="flat",
            cursor="hand2",
            padx=10,
            pady=4,
            command=self.interrupt_chitti,
        )
        self.stop_btn.pack(side="right", padx=(0, 10))

        # Bind mouse drag to move the HUD anywhere on screen
        for widget in (card, left_box, top_row, self.dot_label, self.status_label, self.detail_label):
            widget.bind("<Button-1>", self._start_move)
            widget.bind("<B1-Motion>", self._do_move)

        STATUS_FILE.write_text(
            json.dumps({"state": "Starting", "detail": "Booting engines..."}),
            encoding="utf-8",
        )

        if keyboard is not None:
            try:
                keyboard.add_hotkey("ctrl+alt+p", self.interrupt_chitti)
            except Exception:
                pass

        self._poll_status()

    def _start_move(self, event: tk.Event) -> None:
        self._drag_x = event.x
        self._drag_y = event.y

    def _do_move(self, event: tk.Event) -> None:
        x = self.root.winfo_x() + (event.x - self._drag_x)
        y = self.root.winfo_y() + (event.y - self._drag_y)
        self.root.geometry(f"+{x}+{y}")

    def interrupt_chitti(self) -> None:
        try:
            STATUS_FILE.write_text(
                json.dumps({"state": "Paused", "detail": "Stopped by user"}),
                encoding="utf-8",
            )
            # Kill only the assistant (PID written by voice_assistant.py), never
            # every pythonw.exe on the machine.
            try:
                pid = int(PID_FILE.read_text(encoding="utf-8").strip())
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    capture_output=True,
                    check=False,
                )
                PID_FILE.unlink(missing_ok=True)
            except (OSError, ValueError):
                pass
        finally:
            self.root.destroy()

    def _poll_status(self) -> None:
        try:
            if STATUS_FILE.exists():
                data = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
                state = str(data.get("state", "Listening"))
                detail = str(data.get("detail", "Ready"))
                color = STATUS_COLORS.get(state, "#22c55e")
                self.dot_label.config(fg=color)
                self.status_label.config(text=f"CHITTI • {state}")
                self.detail_label.config(text=detail[:42])
        except Exception:
            pass
        self.root.after(250, self._poll_status)

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    ChittiHUDOverlay().run()