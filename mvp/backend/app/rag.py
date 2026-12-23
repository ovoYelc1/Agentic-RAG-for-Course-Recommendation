import hashlib
import os
import re
from pathlib import Path

import chromadb

from .seed import fetch_courses


DIMENSIONS = 256
TOKEN_RE = re.compile(r"[a-zA-Z0-9+#.-]+|[\u4e00-\u9fff]")


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text or "")]


def _embedding(text: str) -> list[float]:
    vector = [0.0] * DIMENSIONS
    for token in _tokens(text):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:2], "big") % DIMENSIONS
        vector[index] += 1.0
    norm = sum(value * value for value in vector) ** 0.5 or 1.0
    return [value / norm for value in vector]


class CourseRAG:
    def __init__(self, path: str):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=path)
        self.collection = self.client.get_or_create_collection(
            "mvp_courses",
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _text(course: dict) -> str:
        return " ".join(
            [
                course.get("title", ""),
                course.get("category", ""),
                course.get("level", ""),
                course.get("description", ""),
            ]
        )

    def rebuild(self) -> int:
        courses = fetch_courses()
        existing = self.collection.get()
        if existing.get("ids"):
            self.collection.delete(ids=existing["ids"])
        if not courses:
            return 0
        self.collection.add(
            ids=[str(course["id"]) for course in courses],
            documents=[self._text(course) for course in courses],
            embeddings=[_embedding(self._text(course)) for course in courses],
            metadatas=[
                {
                    "course_id": str(course["id"]),
                    "title": course["title"],
                    "category": course["category"],
                    "level": course["level"],
                    "price": float(course["price"]),
                    "description": course["description"],
                    "status": course["status"],
                }
                for course in courses
            ],
        )
        return len(courses)

    def upsert(self, course: dict) -> None:
        if course.get("status") != "published":
            self.delete(course["id"])
            return
        text = self._text(course)
        metadata = {
            "course_id": str(course["id"]),
            "title": course["title"],
            "category": course["category"],
            "level": course["level"],
            "price": float(course["price"]),
            "description": course["description"],
            "status": course["status"],
        }
        self.collection.upsert(
            ids=[str(course["id"])],
            documents=[text],
            embeddings=[_embedding(text)],
            metadatas=[metadata],
        )

    def delete(self, course_id: int) -> None:
        self.collection.delete(ids=[str(course_id)])

    def search(
        self,
        query: str,
        category: str | None = None,
        level: str | None = None,
        max_price: float | None = None,
        limit: int = 5,
    ) -> list[dict]:
        where_parts = [{"status": "published"}]
        if category:
            where_parts.append({"category": category})
        if level:
            where_parts.append({"level": level})
        if max_price is not None:
            where_parts.append({"price": {"$lte": float(max_price)}})
        where = where_parts[0] if len(where_parts) == 1 else {"$and": where_parts}
        result = self.collection.query(
            query_embeddings=[_embedding(query)],
            n_results=max(limit * 3, 10),
            where=where,
        )
        metadatas = (result.get("metadatas") or [[]])[0]
        if not metadatas:
            return []
        query_tokens = set(_tokens(query))

        def score(course: dict) -> float:
            text_tokens = set(_tokens(self._text(course)))
            overlap = len(query_tokens & text_tokens)
            return overlap / max(len(query_tokens), 1)

        return sorted(metadatas, key=score, reverse=True)[:limit]
