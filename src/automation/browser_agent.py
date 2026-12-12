from typing import Any
from playwright.sync_api import sync_playwright  # type: ignore


class ChittiBrowserAgent:
    def __init__(self, cdp_url: str = "http://localhost:9222") -> None:
        self.cdp_url = cdp_url

    def _run_with_browser(self, callback: Any) -> str:
        try:
            with sync_playwright() as p:
                browser = p.chromium.connect_over_cdp(self.cdp_url, timeout=3000)
                contexts = browser.contexts
                if not contexts or not contexts[0].pages:
                    return "No open Chrome tabs found."
                pages = contexts[0].pages
                return str(callback(pages))
        except Exception:
            return (
                "Chrome remote debugging is not active. "
                "Start Chrome with --remote-debugging-port=9222 first."
            )

    def list_tabs(self) -> str:
        def _action(pages: list[Any]) -> str:
            titles = [f"{i + 1}. {p.title() or p.url}" for i, p in enumerate(pages)]
            return "Open tabs: " + " | ".join(titles)

        return self._run_with_browser(_action)

    def switch_tab(self, query: str) -> str:
        target = query.lower().strip()

        def _action(pages: list[Any]) -> str:
            for page in pages:
                if target in page.title().lower() or target in page.url.lower():
                    page.bring_to_front()
                    return f"Switched to tab: {page.title() or page.url}."
            return f"No open tab matching '{query}'."

        return self._run_with_browser(_action)

    def close_tab(self, query: str | None = None) -> str:
        def _action(pages: list[Any]) -> str:
            if not query:
                active = pages[-1]
                title = active.title() or active.url
                active.close()
                return f"Closed tab: {title}."

            target = query.lower().strip()
            for page in pages:
                if target in page.title().lower() or target in page.url.lower():
                    title = page.title() or page.url
                    page.close()
                    return f"Closed tab: {title}."
            return f"No open tab matching '{query}'."

        return self._run_with_browser(_action)

    def open_url(self, url: str) -> str:
        full_url = url if url.startswith(("http://", "https://")) else f"https://{url}"

        def _action(pages: list[Any]) -> str:
            ctx = pages[0].context
            new_page = ctx.new_page()
            new_page.goto(full_url, wait_until="domcontentloaded", timeout=15000)
            return f"Opened {full_url}."

        return self._run_with_browser(_action)

    def click_element(self, visible_text: str) -> str:
        def _action(pages: list[Any]) -> str:
            page = pages[-1]
            page.bring_to_front()
            locator = page.get_by_text(visible_text, exact=False).first
            locator.click(timeout=3000)
            return f"Clicked '{visible_text}' in Chrome."

        return self._run_with_browser(_action)

    def fill_input(self, placeholder_or_label: str, value: str, submit: bool = True) -> str:
        def _action(pages: list[Any]) -> str:
            page = pages[-1]
            page.bring_to_front()
            box = page.get_by_placeholder(placeholder_or_label, exact=False).first
            if box.count() == 0:
                box = page.get_by_label(placeholder_or_label, exact=False).first
            box.fill(value, timeout=3000)
            if submit:
                box.press("Enter")
            return f"Typed '{value}' into '{placeholder_or_label}'."

        return self._run_with_browser(_action)

    def read_active_page_text(self, max_chars: int = 3500) -> str:
        def _action(pages: list[Any]) -> str:
            page = pages[-1]
            text = page.inner_text("body")
            cleaned = " ".join(text.split())
            return cleaned[:max_chars]

        return self._run_with_browser(_action)