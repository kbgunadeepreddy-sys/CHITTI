import hashlib
import os
import sys
from pathlib import Path
from typing import Any
import chromadb  # type: ignore
import requests
from pypdf import PdfReader  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets `python src/ai/rag_engine.py` find config
from config import DB_DIR, KNOWLEDGE_DIR


class ChittiRAGEngine:
    def __init__(
        self,
        knowledge_dir: str = str(KNOWLEDGE_DIR),
        db_dir: str = str(DB_DIR),
        ollama_url: str = "http://localhost:11434",
        embed_model: str = "nomic-embed-text",
        chat_model: str = "qwen3:4b-instruct",
    ) -> None:
        self.knowledge_dir = Path(knowledge_dir)
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.ollama_url = ollama_url.rstrip("/")
        self.embed_model = embed_model
        self.chat_model = chat_model

        self.client: Any = chromadb.PersistentClient(path=str(self.db_dir))
        self.collection: Any = self.client.get_or_create_collection(
            name="chitti_knowledge",
            metadata={"hnsw:space": "cosine"},
        )
        self.sync_knowledge_folder()

    # 1. EMBEDDING VIA LOCAL OLLAMA
    def _embed(self, text: str) -> list[float]:
        res = requests.post(
            f"{self.ollama_url}/api/embeddings",
            json={"model": self.embed_model, "prompt": text, "keep_alive": -1},
            timeout=15,
        )
        res.raise_for_status()
        return list(res.json()["embedding"])

    # 2. TEXT EXTRACTION & CHUNKING
    def _read_file(self, path: Path) -> str:
        ext = path.suffix.lower()
        if ext == ".pdf":
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        return path.read_text(encoding="utf-8", errors="ignore")

    def _chunk_text(self, text: str, chunk_size: int = 550, overlap: int = 100) -> list[str]:
        cleaned = " ".join(text.split())
        if not cleaned:
            return []
        chunks: list[str] = []
        start = 0
        while start < len(cleaned):
            end = start + chunk_size
            chunks.append(cleaned[start:end])
            start += chunk_size - overlap
        return chunks

    def _file_hash(self, path: Path) -> str:
        return hashlib.md5(path.read_bytes()).hexdigest()

    # 3. INCREMENTAL SYNC OF THE knowledge/ FOLDER
    def sync_knowledge_folder(self) -> int:
        supported = {".txt", ".md", ".pdf", ".csv"}  # notes only; code/JSON files add noise
        existing = self.collection.get(include=["metadatas"])
        indexed_hashes: dict[str, str] = {}
        for meta in existing.get("metadatas") or []:
            if meta and "source" in meta and "file_hash" in meta:
                indexed_hashes[meta["source"]] = meta["file_hash"]

        updated_files = 0
        for file_path in self.knowledge_dir.rglob("*"):
            if not file_path.is_file() or file_path.suffix.lower() not in supported:
                continue
            source_key = str(file_path.resolve())
            current_hash = self._file_hash(file_path)
            source_id = hashlib.md5(source_key.encode("utf-8")).hexdigest()[:8]

            if indexed_hashes.get(source_key) == current_hash:
                continue

            # Remove stale chunks for this file before re-indexing
            self.collection.delete(where={"source": source_key})
            raw_text = self._read_file(file_path)
            chunks = self._chunk_text(raw_text)
            if not chunks:
                continue

            ids: list[str] = []
            embeddings: list[list[float]] = []
            documents: list[str] = []
            metadatas: list[dict[str, Any]] = []

            for idx, chunk in enumerate(chunks):
                try:
                    vec = self._embed(chunk)
                except Exception:
                    continue
                ids.append(f"{source_id}_{current_hash}_{idx}")  # source_id keeps identical files from colliding
                embeddings.append(vec)
                documents.append(chunk)
                metadatas.append(
                    {
                        "source": source_key,
                        "filename": file_path.name,
                        "file_hash": current_hash,
                        "chunk_index": idx,
                    }
                )

            if ids:
                self.collection.add(
                    ids=ids,
                    embeddings=embeddings,
                    documents=documents,
                    metadatas=metadatas,
                )
                updated_files += 1

        return updated_files

    # 4. ADD LIVE NOTES BY VOICE
    def add_note(self, title: str, content: str) -> str:
        safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in title.strip()) or "voice_note"
        note_path = self.knowledge_dir / f"{safe_name}.md"
        with open(note_path, "a", encoding="utf-8") as f:
            f.write(f"\n\n## {title}\n{content.strip()}\n")
        self.sync_knowledge_folder()
        return f"Saved '{title}' to knowledge base."

    # 5. RETRIEVE TOP CHUNKS
    def retrieve(self, query: str, top_k: int = 3, max_distance: float = 0.45) -> list[dict[str, Any]]:
        if self.collection.count() == 0:
            return []
        q_vec = self._embed(query)
        results = self.collection.query(
            query_embeddings=[q_vec],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        matches: list[dict[str, Any]] = []
        for doc, meta, dist in zip(docs, metas, dists):
            if dist <= max_distance:
                matches.append(
                    {
                        "text": doc,
                        "filename": (meta or {}).get("filename", "unknown"),
                        "distance": round(float(dist), 3),
                    }
                )
        return matches

    # 6. GROUNDED RAG ANSWER
    def answer_query(self, query: str) -> str | None:
        matches = self.retrieve(query)
        if not matches:
            return None  # Nothing relevant in local notes -> let caller fall back to web/general LLM

        context_block = "\n\n".join(
            f"[{m['filename']}]\n{m['text']}" for m in matches
        )
        prompt = (
            "You are CHITTI, a fast offline desktop assistant. "
            "Answer the user's question concisely using ONLY the personal notes below. "
            "If the notes do not contain the answer, reply with exactly: NOT_IN_NOTES\n\n"
            f"NOTES:\n{context_block}\n\n"
            f"QUESTION: {query}\nANSWER:"
        )
        res = requests.post(
            f"{self.ollama_url}/api/generate",
            json={
                "model": self.chat_model,
                "prompt": prompt,
                "stream": False,
                "keep_alive": -1,
                "options": {"num_ctx": 2048, "temperature": 0.2},
            },
            timeout=15,
        ).json()
        reply = str(res.get("response", "")).strip()
        if not reply or "NOT_IN_NOTES" in reply:
            return None  # let the caller fall back to the general LLM
        return reply


if __name__ == "__main__":
    rag = ChittiRAGEngine()
    print("Indexed chunks:", rag.collection.count())
    rag.add_note("Hackathon Plan", "Hack With Hyderabad 4.0 at Microsoft Hyderabad on December 18, 2026.")
    print("Test answer:", rag.answer_query("When and where is my hackathon?"))
    