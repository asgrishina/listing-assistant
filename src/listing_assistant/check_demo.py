"""Compare the demo page with the Python assistant on test photos and test titles.

Run: python -m listing_assistant.check_demo
"""

import base64
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
from playwright.sync_api import Page, sync_playwright

BROWSERS = ["chromium", "firefox"]
SAMPLE = 500
OUT = Path("reports/demo_check.json")

LOAD = """async () => {
  const { Assistant } = await import("./assistant.js");
  window.assistant = await Assistant.load("models");
}"""
CATEGORIES = """async (photo) => {
  const file = await (await fetch(`data:;base64,${photo}`)).blob();
  const start = performance.now();
  const answer = await assistant.categories(file);
  return { ...answer, time: performance.now() - start };
}"""
NEXT_WORDS = "([text, category]) => assistant.nextWords(text, category)"


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass


@contextmanager
def open_page(folder: Path, browser: str = "chromium") -> Iterator[Page]:
    """Serve the folder on this computer and open its page in a browser without a window."""
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=folder)) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with sync_playwright() as playwright:
            page = getattr(playwright, browser).launch().new_page()
            page.goto(f"http://127.0.0.1:{server.server_port}")
            page.wait_for_selector("#listing:enabled")
            page.evaluate(LOAD)
            yield page
        server.shutdown()


def ask_category(page: Page, photo: bytes) -> tuple[str | None, list[tuple[str, float]], float]:
    """Return the same answer as Assistant.categories(), and the time in milliseconds."""
    answer = page.evaluate(CATEGORIES, base64.b64encode(photo).decode())
    candidates = [(c["category"], c["confidence"]) for c in answer["candidates"]]
    return answer["category"], candidates, answer["time"]


def ask_words(page: Page, text: str, category: str) -> list[str]:
    return page.evaluate(NEXT_WORDS, [text, category])


def ask_all(browser: str, files: list[bytes], questions: list[tuple[str, str]]) -> tuple:
    with open_page(Path("demo"), browser) as page:
        answers = [ask_category(page, file) for file in files]
        return answers, [ask_words(page, *question) for question in questions]


def main() -> None:
    photos = pd.read_parquet("data/dataset.parquet")
    photos = photos[photos["split"].isin(["test", "out_of_scope"])].sample(SAMPLE, random_state=0)
    files = [Path(path).read_bytes() for path in photos["path"]]
    titles = pd.read_parquet("data/titles.parquet").query("split == 'test'")
    titles = titles.sample(SAMPLE, random_state=0)
    ends = np.random.default_rng(0).random(SAMPLE)  # the seller stops at a random letter
    texts = [title[: int(end * len(title))] for title, end in zip(titles["title"], ends)]
    questions = list(zip(texts, titles["category"]))

    pages = {browser: ask_all(browser, files, questions) for browser in BROWSERS}

    # PyTorch and a browser together need too much memory, so PyTorch starts after the browsers.
    from listing_assistant.assistant import Assistant

    assistant = Assistant(Path("models"))
    categories = [assistant.categories(file, "B") for file in files]
    words = [assistant.next_words(*question) for question in questions]

    report = {"photos": SAMPLE, "titles": SAMPLE, "browsers": {}}
    for browser, (answers, page_words) in pages.items():
        pairs = list(zip(categories, answers))
        report["browsers"][browser] = {
            "same_category": sum(a[0] == b[0] for a, b in pairs),
            "same_best_candidate": sum(a[1][0][0] == b[1][0][0] for a, b in pairs),
            "largest_confidence_difference": round(
                max(abs(a[1][0][1] - b[1][0][1]) for a, b in pairs), 4
            ),
            "same_words": sum(a == b for a, b in zip(words, page_words)),
            "median_photo_ms": round(np.median([time for *_, time in answers])),
        }
        print(browser, report["browsers"][browser], flush=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
