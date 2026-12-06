import threading
import tkinter as tk
from PIL import Image, ImageDraw
import pystray


class ChittiJarvisHUD:
    """
    Borderless top-center JARVIS status pill + Copilot-style Right-Side Response Drawer
    with strict grid layout (zero line overlapping).
    """

    def __init__(self, on_wake_toggle=None, on_cursor_toggle=None, on_quit=None):
        self.on_wake_toggle = on_wake_toggle
        self.on_cursor_toggle = on_cursor_toggle
        self.on_quit = on_quit

        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.94)
        self.root.configure(bg="#090D16")

        self.pill_width = 480
        self.pill_height = 54
        self.screen_w = self.root.winfo_screenwidth()
        self.screen_h = self.root.winfo_screenheight()
        self.x_pos = (self.screen_w - self.pill_width) // 2
        self.y_pos = 14
        self.root.geometry(f"{self.pill_width}x{self.pill_height}+{self.x_pos}+{self.y_pos}")

        # Top-Center Compact Pill Canvas
        self.canvas = tk.Canvas(
            self.root,
            width=self.pill_width,
            height=self.pill_height,
            bg="#090D16",
            highlightthickness=1,
            highlightbackground="#00E5FF",
        )
        self.canvas.pack(fill="both", expand=True)

        self.dot = self.canvas.create_oval(16, 19, 32, 35, fill="#00E5FF", outline="")
        self.title_text = self.canvas.create_text(
            44, 17, anchor="w", text="CHITTI", fill="#00E5FF", font=("Segoe UI", 10, "bold")
        )
        self.sub_text = self.canvas.create_text(
            44, 37, anchor="w", text="Ready...", fill="#E2E8F0", font=("Segoe UI", 9)
        )

        self.drawer_btn = tk.Label(
            self.root,
            text="📄",
            bg="#0F172A",
            fg="#38BDF8",
            font=("Segoe UI", 10),
            cursor="hand2",
            padx=6,
            pady=2,
        )
        self.drawer_btn.place(x=self.pill_width - 36, y=13)
        self.drawer_btn.bind("<Button-1>", lambda _e: self.toggle_side_panel())

        self.canvas.bind("<ButtonPress-1>", self._start_move)
        self.canvas.bind("<B1-Motion>", self._do_move)

        # --- Windows Copilot-Style Right-Side Panel (Strict Grid Layout) ---
        self.panel_width = 440
        self.panel_height = int(self.screen_h * 0.78)
        self.panel_x = self.screen_w - self.panel_width - 16
        self.panel_y = int((self.screen_h - self.panel_height) // 2)
        self.panel_visible = False
        self.last_full_response = ""

        self.side_win = tk.Toplevel(self.root)
        self.side_win.overrideredirect(True)
        self.side_win.attributes("-topmost", True)
        self.side_win.attributes("-alpha", 0.96)
        self.side_win.configure(bg="#0B1120")
        self.side_win.geometry(f"{self.panel_width}x{self.panel_height}+{self.panel_x}+{self.panel_y}")

        self.side_frame = tk.Frame(
            self.side_win,
            bg="#0B1120",
            highlightbackground="#00E5FF",
            highlightthickness=1,
        )
        self.side_frame.pack(fill="both", expand=True)
        self.side_frame.grid_rowconfigure(2, weight=1)
        self.side_frame.grid_columnconfigure(0, weight=1)

        # Row 0: Header Bar
        header = tk.Frame(self.side_frame, bg="#0F172A", height=44)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_propagate(False)

        tk.Label(
            header,
            text="✦ CHITTI AI",
            bg="#0F172A",
            fg="#00E5FF",
            font=("Segoe UI", 11, "bold"),
        ).pack(side="left", padx=14)

        self.close_btn = tk.Label(
            header,
            text="✕",
            bg="#0F172A",
            fg="#94A3B8",
            font=("Segoe UI", 11, "bold"),
            cursor="hand2",
            padx=10,
        )
        self.close_btn.pack(side="right", padx=6)
        self.close_btn.bind("<Button-1>", lambda _e: self.hide_side_panel())

        self.copy_btn = tk.Label(
            header,
            text="Copy",
            bg="#1E293B",
            fg="#E2E8F0",
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
            padx=10,
            pady=4,
        )
        self.copy_btn.pack(side="right", padx=6, pady=8)
        self.copy_btn.bind("<Button-1>", lambda _e: self._copy_response())

        # Row 1: Fixed-Height Question Box (prevents text collision)
        self.prompt_box = tk.Text(
            self.side_frame,
            height=2,
            bg="#111827",
            fg="#7DD3FC",
            font=("Segoe UI", 9, "italic"),
            wrap="word",
            relief="flat",
            padx=12,
            pady=6,
        )
        self.prompt_box.grid(row=1, column=0, sticky="ew")
        self.prompt_box.config(state="disabled")

        # Row 2: Scrollable Response Body
        body_frame = tk.Frame(self.side_frame, bg="#0B1120")
        body_frame.grid(row=2, column=0, sticky="nsew", padx=8, pady=8)
        body_frame.grid_rowconfigure(0, weight=1)
        body_frame.grid_columnconfigure(0, weight=1)

        scrollbar = tk.Scrollbar(body_frame, bg="#1E293B", troughcolor="#0B1120")
        scrollbar.grid(row=0, column=1, sticky="ns")

        self.response_box = tk.Text(
            body_frame,
            bg="#0B1120",
            fg="#F1F5F9",
            insertbackground="#00E5FF",
            font=("Segoe UI", 11),
            wrap="word",
            relief="flat",
            padx=10,
            pady=8,
            spacing1=4,
            spacing2=3,
            spacing3=8,
            yscrollcommand=scrollbar.set,
        )
        self.response_box.grid(row=0, column=0, sticky="nsew")
        scrollbar.config(command=self.response_box.yview)
        self.response_box.config(state="disabled")

        self.is_hidden = True
        self.root.withdraw()
        self.side_win.withdraw()

        self.tray_icon = None
        threading.Thread(target=self._start_tray, daemon=True).start()

    def _start_move(self, event):
        self._drag_x = event.x
        self._drag_y = event.y

    def _do_move(self, event):
        x = self.root.winfo_x() + (event.x - self._drag_x)
        y = self.root.winfo_y() + (event.y - self._drag_y)
        self.root.geometry(f"+{x}+{y}")

    def _copy_response(self):
        if not self.last_full_response:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(self.last_full_response)
        self.copy_btn.config(text="Copied!", fg="#22C55E")
        self.root.after(1500, lambda: self.copy_btn.config(text="Copy", fg="#E2E8F0"))

    def show_side_panel(self, question: str, answer: str) -> None:
        def _apply():
            self.last_full_response = answer

            self.prompt_box.config(state="normal")
            self.prompt_box.delete("1.0", "end")
            self.prompt_box.insert("1.0", f"Q: {question}" if question else "CHITTI Response")
            self.prompt_box.config(state="disabled")

            self.response_box.config(state="normal")
            self.response_box.delete("1.0", "end")
            self.response_box.insert("1.0", answer)
            self.response_box.see("1.0")
            self.response_box.config(state="disabled")

            self.side_win.deiconify()
            self.side_win.lift()
            self.panel_visible = True

        self.root.after(0, _apply)

    def hide_side_panel(self) -> None:
        def _apply():
            self.side_win.withdraw()
            self.panel_visible = False

        self.root.after(0, _apply)

    def toggle_side_panel(self) -> None:
        if self.panel_visible:
            self.hide_side_panel()
        elif self.last_full_response:
            self.root.after(0, lambda: (self.side_win.deiconify(), self.side_win.lift()))
            self.panel_visible = True

    def update_status(self, mode: str, subtitle: str = "", full_answer: str = "", user_question: str = "") -> None:
        palette = {
            "STANDBY": ("#475569", "CHITTI • STANDBY"),
            "LISTENING": ("#00E5FF", "CHITTI • LISTENING"),
            "THINKING": ("#A855F7", "CHITTI • THINKING"),
            "SPEAKING": ("#22C55E", "CHITTI • SPEAKING"),
            "CURSOR": ("#F59E0B", "CHITTI • FINGER CURSOR"),
        }
        color, label = palette.get(mode, ("#00E5FF", f"CHITTI • {mode}"))
        compact_sub = (subtitle[:58] + "...") if len(subtitle) > 61 else subtitle

        def _apply():
            if mode == "STANDBY":
                if not self.is_hidden:
                    self.root.withdraw()
                    self.is_hidden = True
                return

            if self.is_hidden:
                self.root.deiconify()
                self.root.lift()
                self.is_hidden = False

            self.canvas.configure(highlightbackground=color)
            self.canvas.itemconfigure(self.dot, fill=color)
            self.canvas.itemconfigure(self.title_text, text=label, fill=color)
            self.canvas.itemconfigure(self.sub_text, text=compact_sub)

        self.root.after(0, _apply)

        rich_text = full_answer or (subtitle if mode == "SPEAKING" and len(subtitle) > 130 else "")
        if rich_text:
            self.show_side_panel(user_question, rich_text)

    def _create_tray_image(self):
        img = Image.new("RGBA", (64, 64), (9, 13, 22, 255))
        draw = ImageDraw.Draw(img)
        draw.ellipse((8, 8, 56, 56), outline=(0, 229, 255, 255), width=5)
        draw.ellipse((22, 22, 42, 42), fill=(0, 229, 255, 255))
        return img

    def _start_tray(self):
        menu = pystray.Menu(
            pystray.MenuItem("Activate / Listen (Ctrl+Shift)", lambda: self.on_wake_toggle and self.on_wake_toggle()),
            pystray.MenuItem("Open / Hide Side Panel", lambda: self.toggle_side_panel()),
            pystray.MenuItem("Toggle Finger Cursor", lambda: self.on_cursor_toggle and self.on_cursor_toggle()),
            pystray.MenuItem("Exit CHITTI", lambda: self._quit_all()),
        )
        self.tray_icon = pystray.Icon("CHITTI_JARVIS", self._create_tray_image(), "CHITTI AI OS Agent", menu)
        self.tray_icon.run()

    def _quit_all(self):
        if self.tray_icon:
            self.tray_icon.stop()
        if self.on_quit:
            self.on_quit()
        self.root.after(0, self.root.quit)

    def run(self):
        self.root.mainloop()