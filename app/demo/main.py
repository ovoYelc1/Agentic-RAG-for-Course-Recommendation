import asyncio
import json
import logging
import re
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .config import CHROMA_PATH, DEMO_ACCESS_KEY
from .llm import answer, stream_answer
from .mq import consume_events
from .rag import CourseRAG
from .redis_store import (
    append_history,
    check_rate_limit,
    client as redis_client,
    get_cached,
    get_history,
    set_cached,
)
from .seed import get_course, init_database

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
rag = CourseRAG(CHROMA_PATH)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    session_id: str = Field(min_length=8, max_length=80)


def _filters(message: str) -> dict:
    text = message.lower()
    category = next(
        (value for value, words in {
            "backend": ("后端", "java", "spring", "redis", "rabbitmq", "go", "api"),
            "frontend": ("前端", "vue", "react", "typescript", "css", "html"),
            "data": ("数据", "python", "sql", "机器学习", "rag", "prompt"),
            "devops": ("运维", "docker", "kubernetes", "k8s", "linux", "nginx", "git", "部署"),
        }.items() if any(word in text for word in words)),
        None,
    )
    level = next(
        (value for value, words in {
            "beginner": ("入门", "初学", "基础", "新手"),
            "intermediate": ("进阶", "中级", "实战"),
            "advanced": ("高级", "进阶高级"),
        }.items() if any(word in text for word in words)),
        None,
    )
    price_match = re.search(r"(?:不超过|以内|预算|低于|小于|最多)\s*[¥￥]?\s*(\d+(?:\.\d+)?)", text)
    max_price = float(price_match.group(1)) if price_match else None
    return {"category": category, "level": level, "max_price": max_price}


def _intent(message: str) -> str:
    text = message.lower().strip()
    if any(word in text for word in ("退款", "退费", "退课", "退钱")):
        return "refund_faq"
    if any(
        phrase in text
        for phrase in ("什么是", "什么叫", "是什么意思", "怎么理解", "解释一下", "介绍一下")
    ):
        return "definition"
    if any(
        word in text
        for word in ("推荐", "找课程", "找一门", "有哪些课程", "有什么课程", "课程推荐")
    ):
        return "course_recommend"
    if "课程" in text and any(word in text for word in ("学习", "想学", "适合", "有没有")):
        return "course_recommend"
    return "generic"


def _cached_answer_chunks(text: str, chunk_size: int = 8) -> list[str]:
    words = re.findall(r"[A-Za-z0-9_]+|.", text, re.DOTALL)
    chunks = []
    current = ""
    for word in words:
        while len(word) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(word[:chunk_size])
            word = word[chunk_size:]
        if current and len(current) + len(word) > chunk_size:
            chunks.append(current)
            current = ""
        current += word
    if current:
        chunks.append(current)
    return chunks


async def _ready() -> None:
    await asyncio.to_thread(init_database)
    count = await asyncio.to_thread(rag.rebuild)
    logger.info("database and RAG index ready: %s courses", count)


@asynccontextmanager
async def lifespan(_: FastAPI):
    await _ready()
    consumer = asyncio.create_task(consume_events(rag))
    try:
        yield
    finally:
        consumer.cancel()
        await redis_client.aclose()


app = FastAPI(title="ITCloud AI客服 MVP", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _check_access(x_demo_key: str | None) -> None:
    if DEMO_ACCESS_KEY and x_demo_key != DEMO_ACCESS_KEY:
        raise HTTPException(status_code=401, detail="演示访问密钥无效")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/api/status")
async def status():
    checks = {}
    for name, check in (
        ("redis", redis_client.ping),
    ):
        try:
            checks[name] = bool(await check())
        except Exception:
            checks[name] = False
    checks["rag"] = rag.collection.count() > 0
    return {"status": "ok" if all(checks.values()) else "degraded", "services": checks}


@app.post("/api/chat")
async def chat(
    payload: ChatRequest,
    request: Request,
    x_demo_key: str | None = Header(default=None),
):
    _check_access(x_demo_key)
    client_id = request.client.host if request.client else "unknown"
    if not await check_rate_limit(client_id):
        raise HTTPException(status_code=429, detail="请求太频繁，请稍后再试")
    intent = _intent(payload.message)
    filters = _filters(payload.message) if intent == "course_recommend" else {
        "category": None,
        "level": None,
        "max_price": None,
    }
    cache_key = f"{intent}|{payload.message}|{filters}"
    cached = await get_cached(payload.session_id, cache_key)
    if cached:
        return cached
    courses = []
    if intent == "course_recommend":
        courses = await asyncio.to_thread(
            rag.search,
            payload.message,
            filters["category"],
            filters["level"],
            filters["max_price"],
            5,
        )
    history = await get_history(payload.session_id)
    text = await answer(payload.message, courses, history, intent)
    result = {
        "answer": text,
        "courses": [
            {
                **course,
                "match_reason": "符合你的分类、难度或预算条件，并通过 RAG 检索排序。",
            }
            for course in courses
        ],
        "intent": intent,
        "filters": filters,
    }
    await append_history(payload.session_id, "user", payload.message)
    await append_history(payload.session_id, "assistant", text)
    await set_cached(payload.session_id, cache_key, result)
    return result


@app.post("/api/chat/stream")
async def chat_stream(
    payload: ChatRequest,
    request: Request,
    x_demo_key: str | None = Header(default=None),
):
    _check_access(x_demo_key)
    client_id = request.client.host if request.client else "unknown"
    if not await check_rate_limit(client_id):
        raise HTTPException(status_code=429, detail="请求太频繁，请稍后再试")

    def event(event_type: str, data) -> str:
        payload = json.dumps({"type": event_type, "data": data}, ensure_ascii=False)
        return f"data: {payload}\n\n"

    async def events():
        try:
            intent = _intent(payload.message)
            filters = _filters(payload.message) if intent == "course_recommend" else {
                "category": None,
                "level": None,
                "max_price": None,
            }
            cache_key = f"{intent}|{payload.message}|{filters}"
            result = await get_cached(payload.session_id, cache_key)
            yield event("intent", intent)
            if result:
                yield event("courses", result["courses"])
                cached_answer = result["answer"]
                chunks = (
                    [cached_answer]
                    if len(cached_answer) <= 24
                    else _cached_answer_chunks(cached_answer)
                )
                for index, chunk in enumerate(chunks):
                    if index:
                        await asyncio.sleep(0.025)
                    yield event("chunk", chunk)
                yield event("done", "")
                return

            courses = []
            if intent == "course_recommend":
                courses = await asyncio.to_thread(
                    rag.search,
                    payload.message,
                    filters["category"],
                    filters["level"],
                    filters["max_price"],
                    5,
                )
            formatted_courses = [
                {
                    **course,
                    "match_reason": "符合你的分类、难度或预算条件，并通过 RAG 检索排序。",
                }
                for course in courses
            ]
            yield event("courses", formatted_courses)

            history = await get_history(payload.session_id)
            chunks = []
            async for chunk in stream_answer(payload.message, courses, history, intent):
                chunks.append(chunk)
                yield event("chunk", chunk)

            text = "".join(chunks).strip()
            result = {
                "answer": text,
                "courses": formatted_courses,
                "intent": intent,
                "filters": filters,
            }
            await append_history(payload.session_id, "user", payload.message)
            await append_history(payload.session_id, "assistant", text)
            await set_cached(payload.session_id, cache_key, result)
            yield event("done", "")
        except HTTPException as exc:
            yield event("error", exc.detail)
        except Exception:
            logger.exception("stream failed")
            yield event("error", "服务暂时不可用，请稍后重试")

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/history")
async def history(session_id: str, x_demo_key: str | None = Header(default=None)):
    _check_access(x_demo_key)
    return {"messages": await get_history(session_id)}
