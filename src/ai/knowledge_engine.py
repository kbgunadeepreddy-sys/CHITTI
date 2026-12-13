import os
import glob
import logging
from typing import List

logger = logging.getLogger("ChittiKnowledge")

try:
    from ddgs import DDGS
except Exception:
    try:
        from duckduckgo_search import DDGS
    except Exception:
        DDGS = None


class ChittiKnowledgeEngine:
    r"""Combines local Markdown/text notes (the knowledge/ folder) + live web search (DDGS)."""

    def __init__(self, knowledge_dir: str):
        self.knowledge_dir = knowledge_dir
        os.makedirs(self.knowledge_dir, exist_ok=True)

    def search_local_notes(self, query: str, max_chunks: int = 3) -> str:
        r"""Fast keyword overlap search across .txt and .md files in the knowledge folder."""
        words = {w.lower() for w in query.split() if len(w) > 2}
        if not words:
            return ""

        scored_chunks: List[tuple[int, str]] = []
        files = glob.glob(os.path.join(self.knowledge_dir, "**", "*.md"), recursive=True) + \
                glob.glob(os.path.join(self.knowledge_dir, "**", "*.txt"), recursive=True)

        for fpath in files:
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
                fname = os.path.basename(fpath)
                paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
                for para in paragraphs:
                    p_low = para.lower()
                    score = sum(2 if w in fname.lower() else 1 for w in words if w in p_low)
                    if score > 0:
                        scored_chunks.append((score, f"[Note: {fname}]\n{para[:650]}"))
            except Exception as e:
                logger.warning(f"Failed reading note {fpath}: {e}")

        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        return "\n\n".join(chunk for _, chunk in scored_chunks[:max_chunks])

    def search_web(self, query: str, max_results: int = 4) -> str:
        """Fetches live web snippets via DuckDuckGo without any API key."""
        if DDGS is None:
            return ""
        try:
            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=max_results):
                    title = r.get("title", "").strip()
                    body = r.get("body", "").strip()
                    if title or body:
                        results.append(f"- {title}: {body}")
            return "\n".join(results)
        except Exception as e:
            logger.warning(f"Live web search failed: {e}")
            return ""

    def gather_context(self, query: str, use_web: bool = True) -> str:
        """Returns combined personal notes + live web context."""
        parts = []
        local_ctx = self.search_local_notes(query)
        if local_ctx:
            parts.append("PERSONAL NOTES:\n" + local_ctx)
        if use_web:
            web_ctx = self.search_web(query)
            if web_ctx:
                parts.append("LIVE WEB FACTS:\n" + web_ctx)
        return "\n\n".join(parts)

