"""Central paths for CHITTI. Everything is relative to the repo root.

Override the root with the CHITTI_HOME environment variable if you keep
runtime data (chroma_db, notes, logs) somewhere else.
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("CHITTI_HOME") or Path(__file__).resolve().parents[1])

KNOWLEDGE_DIR = ROOT / "knowledge"
DB_DIR = ROOT / "chroma_db"
OUTPUT_DIR = ROOT / "output"
WORKSPACE_DIR = ROOT / "workspace"
MODELS_DIR = ROOT / "models"
VOSK_MODEL_PATH = MODELS_DIR / "vosk-model-small-en-us-0.15"
BASE_RESUME = KNOWLEDGE_DIR / "base_resume.txt"

# Runtime state shared by the assistant and the HUD (git-ignored).
STATUS_FILE = ROOT / "status.json"
PID_FILE = ROOT / "chitti.pid"
