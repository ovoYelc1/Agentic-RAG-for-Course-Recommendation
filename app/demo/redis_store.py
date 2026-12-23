import hashlib
import json
import time

import redis.asyncio as redis

from .config import REDIS_URL


client = redis.from_url(REDIS_URL, decode_responses=True)


def _cache_key(session_id: str, message: str) -> str:
    digest = hashlib.sha256(message.strip().lower().encode("utf-8")).hexdigest()[:24]
    return f"mvp:answer:{session_id}:{digest}"


async def get_history(session_id: str) -> list[dict]:
    values = await client.lrange(f"mvp:history:{session_id}", -12, -1)
    return [json.loads(value) for value in values]


async def append_history(session_id: str, role: str, content: str) -> None:
    key = f"mvp:history:{session_id}"
    await client.rpush(
        key,
        json.dumps({"role": role, "content": content}, ensure_ascii=False),
    )
    await client.expire(key, 86400)


async def get_cached(session_id: str, message: str) -> dict | None:
    value = await client.get(_cache_key(session_id, message))
    return json.loads(value) if value else None


async def set_cached(session_id: str, message: str, result: dict) -> None:
    await client.setex(_cache_key(session_id, message), 3600, json.dumps(result, ensure_ascii=False))


async def clear_answer_cache() -> None:
    cursor = 0
    while True:
        cursor, keys = await client.scan(cursor=cursor, match="mvp:answer:*", count=200)
        if keys:
            await client.delete(*keys)
        if cursor == 0:
            break


async def check_rate_limit(client_id: str) -> bool:
    bucket = f"mvp:rate:{client_id}:{int(time.time() // 60)}"
    count = await client.incr(bucket)
    await client.expire(bucket, 70)
    return count <= 30
