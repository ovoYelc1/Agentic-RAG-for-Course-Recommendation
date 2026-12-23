import os

from openai import AsyncOpenAI


def _fallback(query: str, courses: list[dict]) -> str:
    if not courses:
        return f"没有找到完全符合“{query}”的已发布课程。你可以放宽预算或换一个学习方向。"
    names = "、".join(course["title"] for course in courses[:3])
    return f"根据你的条件，我找到 {len(courses)} 门课程：{names}。下面的课程卡片列出了价格、难度和推荐理由。"


async def answer(query: str, courses: list[dict], history: list[dict]) -> str:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return _fallback(query, courses)
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL") or None,
    )
    context = "\n".join(
        f"- {course['title']} | {course['category']} | {course['level']} | ¥{course['price']}: {course['description']}"
        for course in courses
    ) or "没有符合硬条件的课程。"
    messages = [
        {
            "role": "system",
            "content": (
                "你是 ITCloud 云课堂客服。只能依据给定课程上下文回答。"
                "如果上下文为空，明确说没有符合条件的课程，不要推荐上下文外的课程。"
                "回答简洁、友好，使用中文。"
            ),
        },
        *history[-6:],
        {
            "role": "user",
            "content": f"用户问题：{query}\n课程上下文：\n{context}",
        },
    ]
    response = await client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        messages=messages,
        temperature=0.2,
        max_tokens=500,
        timeout=30,
    )
    return (response.choices[0].message.content or "").strip() or _fallback(query, courses)
