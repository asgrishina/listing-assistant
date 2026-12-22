"""REST API of the listing assistant.

Run: uvicorn listing_assistant.api:app
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from listing_assistant.assistant import Assistant, BadImage

MAX_FILE_BYTES = 10_000_000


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


@asynccontextmanager
async def load_models(app: FastAPI):
    app.state.assistant = Assistant(Path(os.environ.get("MODEL_DIR", "models")))
    yield


app = FastAPI(title="Listing assistant", lifespan=load_models)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/category")
def category(photo: UploadFile, request: Request) -> CategoryAnswer:
    """Suggest a category for a product photo."""
    data = photo.file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, "The file is larger than 10 MB")
    assistant: Assistant = request.app.state.assistant
    try:
        best = assistant.categories(data)
    except BadImage as error:
        raise HTTPException(400, str(error)) from error
    name, confidence = best[0]
    return CategoryAnswer(
        category=name if confidence >= assistant.limit else None,
        candidates=[Candidate(category=c, confidence=round(p, 4)) for c, p in best],
    )


@app.post("/title")
def title(question: TitleQuestion, request: Request) -> TitleAnswer:
    """Suggest the next word of a product title."""
    assistant: Assistant = request.app.state.assistant
    if question.category not in assistant.title_categories:
        raise HTTPException(422, f"Unknown category: {question.category}")
    return TitleAnswer(words=assistant.next_words(question.text, question.category))
