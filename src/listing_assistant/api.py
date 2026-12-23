"""REST API of the listing assistant.

Run: uvicorn listing_assistant.api:app
Settings (environment): MODEL_DIR, EVENT_LOG, and SHARE_B, the share of the sellers who get
version B of the image model. During an A/B test it is 0.5. Without this setting, all get B.
"""

import hashlib
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Form, HTTPException, Request, Response, UploadFile
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from listing_assistant.assistant import Assistant, BadImage

MAX_FILE_BYTES = 10_000_000
TEST_NAME = "image-model"  # another name gives another split of the sellers
MANUAL = "manual"

EVENTS = logging.getLogger("listing_assistant.events")
EVENTS.setLevel(logging.INFO)
EVENTS.propagate = False

# Live measurements for the dashboard
ANSWER_TIME = Histogram(
    "answer_seconds",
    "Time to answer a request",
    ["path", "status"],
    # Small steps, because the dashboard can only estimate a value between two steps
    buckets=[0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.14]
    + [0.16, 0.18, 0.2, 0.25, 0.3, 0.4, 0.5, 1, 2.5],
)
PHOTOS = Counter(
    "photos", "Photos by category. Without a category: manual", ["version", "category"]
)
LISTINGS = Counter("listings", "Published products by work of the seller", ["version", "work"])
LETTERS = Counter("title_letters", "Key presses that the titles need without help")
KEY_PRESSES = Counter("title_key_presses", "Key presses of the sellers")


class Candidate(BaseModel):
    category: str
    confidence: float


class CategoryAnswer(BaseModel):
    category: str | None = Field(description="Empty if the seller must choose the category")
    candidates: list[Candidate]


class TitleQuestion(BaseModel):
    text: str = Field(max_length=500, description="Text that the seller typed until now")
    category: str = "unknown"


class TitleAnswer(BaseModel):
    words: list[str]


class Listing(BaseModel):
    """The website sends this when a seller publishes a product."""

    seller: str = Field(max_length=100)
    product: str = Field(max_length=100)
    suggested: str | None = Field(max_length=100, description="Category from the photo")
    category: str = Field(max_length=100, description="Category that the seller published")
    waited_ms: float = Field(ge=0, description="Time that the seller waited for the category")
    letters: int = Field(ge=0, description="Key presses that the title needs without help")
    key_presses: int = Field(ge=0)


def version_for(seller: str, share_b: float) -> str:
    """Split the sellers at random. The same seller always gets the same version."""
    digest = hashlib.sha256(f"{TEST_NAME}:{seller}".encode()).digest()
    return "B" if int.from_bytes(digest[:4]) / 2**32 < share_b else "A"


@asynccontextmanager
async def start(app: FastAPI):
    share_b = float(os.environ.get("SHARE_B", "1"))
    versions = ["B"] if share_b >= 1 else ["A"] if share_b <= 0 else ["A", "B"]
    app.state.share_b = share_b
    app.state.assistant = Assistant(Path(os.environ.get("MODEL_DIR", "models")), versions)
    log = Path(os.environ.get("EVENT_LOG", "logs/events.jsonl"))
    log.parent.mkdir(exist_ok=True)
    handler = logging.FileHandler(log)
    EVENTS.addHandler(handler)
    yield
    EVENTS.removeHandler(handler)
    handler.close()


app = FastAPI(title="Listing assistant", lifespan=start)


@app.middleware("http")
async def measure(request: Request, call_next):
    begin = time.perf_counter()
    status = 500  # stays if the request ends with an unexpected error
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path = route.path if route else "other"  # random addresses must not create new series
        ANSWER_TIME.labels(path, status).observe(time.perf_counter() - begin)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/category")
def category(
    photo: UploadFile, request: Request, seller: Annotated[str, Form(max_length=100)] = ""
) -> CategoryAnswer:
    """Suggest a category for a product photo."""
    data = photo.file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, "The file is larger than 10 MB")
    version = version_for(seller, request.app.state.share_b)
    try:
        name, candidates = request.app.state.assistant.categories(data, version)
    except BadImage as error:
        raise HTTPException(400, str(error)) from error
    PHOTOS.labels(version, name or MANUAL).inc()
    return CategoryAnswer(
        category=name,
        candidates=[Candidate(category=c, confidence=round(p, 4)) for c, p in candidates],
    )


@app.post("/title")
def title(question: TitleQuestion, request: Request) -> TitleAnswer:
    """Suggest the next word of a product title."""
    assistant: Assistant = request.app.state.assistant
    if question.category not in assistant.title_categories:
        raise HTTPException(422, f"Unknown category: {question.category}")
    return TitleAnswer(words=assistant.next_words(question.text, question.category))


@app.post("/listing", status_code=204)
def listing(item: Listing, request: Request) -> None:
    """Record a published product for the A/B test and the dashboard."""
    version = version_for(item.seller, request.app.state.share_b)
    work = "none" if item.category == item.suggested else MANUAL
    LISTINGS.labels(version, work).inc()
    LETTERS.inc(item.letters)
    KEY_PRESSES.inc(item.key_presses)
    event = {"time": round(time.time(), 3), "version": version, **item.model_dump()}
    EVENTS.info(json.dumps(event))
