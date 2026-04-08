from pydantic import BaseModel
from typing import List, Optional


class AskRequest(BaseModel):
    question: str
    top_k: Optional[int] = 4


class RetrievedChunk(BaseModel):
    text: str
    source: str
    chunk_id: int
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    retrieved_chunks: List[RetrievedChunk]
    latency_ms: float