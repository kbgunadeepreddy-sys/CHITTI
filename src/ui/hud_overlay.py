import json
import subprocess
import tkinter as tk
from pathlib import Path

try:
    import keyboard  # type: ignore
except Exception:
    keyboard = None  # type: ignore

STATUS_FILE = Path(r"C:\CHITTI\status.json")
STATUS_COLORS = {
    "Starting": "#38bdf8",
    "Listening": "#22c55e",
    "Thinking": "#3b82f6",
    "Speaking": "#a855f7",
    "Executing": "#f59e0b",
    "Paused": "#ef4444",
}


class ChittiHUDOverlay:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("CHITTI HUD")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.92)
        self.root.configure(bg="#0f172a")

        self.root.geometry("340x118+900+20")

        frame = tk.Frame(self.root, bg="#0f172a", highlightbackground="#334155", highlightthickness=1)
        frame.pack(fill="both", expand=True, padx=2, pady=2)

        header = tk.Frame(frame, bg="#0f172a")
        header.pack(fill="x", padx=10, pady=(8, 2))

        tk.Label(
            header,
            text="CHITTI AGENT",
            font=("Segoe UI", 9, "bold"),
            fg="#94a3b8",
            bg="#0f172a",
        ).pack(side="left")

        self.status_badge = tk.Label(
            header,
            text="● Starting",
            font=("Segoe UI", 9, "bold"),
            fg="#38bdf8",
            bg="#0f172a",
        )
        self.status_badge.pack(side="right")

        self.detail_label = tk.Label(
            frame,
            text="Loading CHITTI engines...",
            font=("Segoe UI", 9),
            fg="#e2e8f0",
            bg="#0f172a",
            anchor="w",
            wraplength=315,
            justify="left",
        )
        self.detail_label.pack(fill="x", padx=10, pady=(2, 6))

        btn_row = tk.Frame(frame, bg="#0f172a")
        btn_row.pack(fill="x", padx=10, pady=(0, 8))

        self.stop_btn = tk.Button(
            btn_row,
            text="Stop / Interrupt (Ctrl+Alt+P)",
            font=("Segoe UI", 8, "bold"),
            fg="#ffffff",
            bg="#dc2626",
            activebackground="#b91c1c",
            activeforeground="#ffffff",
            relief="flat",
            padx=8,
            pady=2,
            command=self.interrupt_chitti,
        )
        self.stop_btn.pack(side="left")

        STATUS_FILE.write_text(
            json.dumps({"state": "Starting", "detail": "Loading CHITTI engines..."}),
            encoding="utf-8",
        )

        if keyboard is not None:
            try:
                keyboard.add_hotkey("ctrl+alt+p", self.interrupt_chitti)
            except Exception:
                pass

        self._poll_status()

    def interrupt_chitti(self) -> None:
        try:
            STATUS_FILE.write_text(
                json.dumps({"state": "Paused", "detail": "Interrupted by user (Ctrl+Alt+P)"}),
                encoding="utf-8",
            )
            subprocess.run(
                ["taskkill", "/F", "/IM", "pythonw.exe"],
                capture_output=True,
                check=False,
            )
        finally:
            self.root.destroy()

    def _poll_status(self) -> None:
        try:
            if STATUS_FILE.exists():
                data = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
                state = str(data.get("state", "Listening"))
                detail = str(data.get("detail", "Ready"))
                color = STATUS_COLORS.get(state, "#22c55e")
                self.status_badge.config(text=f"● {state}", fg=color)
                self.detail_label.config(text=detail)
        except Exception:
            pass
        self.root.after(250, self._poll_status)

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    ChittiHUDOverlay().run()