import shutil
import sys
from pathlib import Path

import requests
from docx import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import BASE_RESUME, OUTPUT_DIR, ROOT


class ChittiWorkspaceAgent:
    def __init__(self, ollama_url: str = "http://localhost:11434", chat_model: str = "qwen3:4b-instruct") -> None:
        self.ollama_url = ollama_url
        self.chat_model = chat_model
        self.base_dir = ROOT
        self.output_dir = OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def tailor_resume_from_jd(
        self,
        job_description: str,
        output_filename: str = "tailored_resume.docx",
        base_resume_path: Path | None = None,
    ) -> str:
        resume_file = base_resume_path or BASE_RESUME
        base_text = resume_file.read_text(encoding="utf-8") if resume_file.exists() else ""
        prompt = (
            "Rewrite and tailor the candidate's resume to match this Job Description without inventing fake experience.\n"
            f"BASE RESUME:\n{base_text}\n\nJOB DESCRIPTION:\n{job_description}\n\n"
            "Output clean, ATS-friendly structured sections."
        )
        res = requests.post(
            f"{self.ollama_url}/api/generate",
            json={"model": self.chat_model, "prompt": prompt, "stream": False},
            timeout=90,
        )
        res.raise_for_status()
        tailored = res.json().get("response", "").strip()

        out_path = self.output_dir / output_filename
        doc = Document()
        for line in tailored.splitlines():
            doc.add_paragraph(line)
        doc.save(str(out_path))
        return f"Saved tailored resume to {out_path}"

    def organize_downloads(self) -> str:
        downloads = Path.home() / "Downloads"
        if not downloads.exists():
            return "Downloads folder not found."
        categories = {
            "PDFs": {".pdf"},
            "Images": {".png", ".jpg", ".jpeg", ".webp", ".gif"},
            "Archives": {".zip", ".rar", ".7z"},
            "Installers": {".exe", ".msi"},
            "Documents": {".docx", ".xlsx", ".pptx", ".txt", ".csv"},
            "Code": {".py", ".js", ".html", ".css", ".json", ".cpp", ".java"},
        }
        moved = 0
        log_lines: list[str] = []
        for item in downloads.iterdir():
            if item.is_file():
                ext = item.suffix.lower()
                for folder, exts in categories.items():
                    if ext in exts:
                        dest_dir = downloads / folder
                        dest_dir.mkdir(exist_ok=True)
                        target = dest_dir / item.name
                        n = 1
                        while target.exists():  # never overwrite an existing file
                            target = dest_dir / f"{item.stem} ({n}){item.suffix}"
                            n += 1
                        shutil.move(str(item), str(target))
                        log_lines.append(f"{item} -> {target}")
                        moved += 1
                        break
        if log_lines:  # record every move so it can be undone by hand
            log_file = self.output_dir / "organize_downloads_log.txt"
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(log_lines) + "\n")
        return f"Organized {moved} files in Downloads."
