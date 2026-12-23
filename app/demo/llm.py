import os

from openai import AsyncOpenAI


def _fallback(query: str, courses: list[dict], intent: str = "course_recommend") -> str:
    if intent == "refund_faq":
        return "我目前没有接入平台的退款政策或订单系统，不能确认具体退款条件。请提供订单信息并联系平台人工客服核实。"
    if intent == "definition" and any(term in query.lower() for term in ("rag", "检索增强生成")):
        return (
            "RAG 是“检索增强生成”：系统先从课程知识库中检索相关资料，再把资料交给模型组织回答。"
            "这样回答能结合课程数据，减少凭空猜测。"
        )
    if intent == "generic":
        return "我可以回答课程相关问题，也可以帮你推荐课程。你想了解哪个方向？"
    if not courses:
        return f"没有找到完全符合“{query}”的已发布课程。你可以放宽预算或换一个学习方向。"
    names = "、".join(course["title"] for course in courses[:3])
    return f"根据你的条件，我找到 {len(courses)} 门课程：{names}。下面的课程卡片列出了价格、难度和推荐理由。"


async def answer(
    query: str,
    courses: list[dict],
    history: list[dict],
    intent: str = "course_recommend",
) -> str:
    messages = _messages(query, courses, history)
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return _fallback(query, courses, intent)
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL") or None,
    )
    response = await client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        messages=messages,
        temperature=0.2,
        max_tokens=500,
        timeout=30,
    )
    return (response.choices[0].message.content or "").strip() or _fallback(query, courses, intent)


async def stream_answer(
    query: str,
    courses: list[dict],
    history: list[dict],
    intent: str = "course_recommend",
):
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        yield _fallback(query, courses, intent)
        return

    client = AsyncOpenAI(
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL") or None,
    )
    streamed_text = ""
    async with client:
        response = await client.chat.completions.create(
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            messages=_messages(query, courses, history),
            temperature=0.2,
            max_tokens=500,
            timeout=30,
            stream=True,
        )
        async for event in response:
            if not event.choices:
                continue
            content = event.choices[0].delta.content
            if content:
                streamed_text += content
                yield content

    if not streamed_text.strip():
        yield _fallback(query, courses, intent)


def _messages(query: str, courses: list[dict], history: list[dict]) -> list[dict]:
    context = "\n".join(
        f"- {course['title']} | {course['category']} | {course['level']} | ¥{course['price']}: {course['description']}"
        for course in courses
    ) or "没有符合硬条件的课程。"
    return [
        {
            "role": "system",
            "content": (
                "你是 ITCloud 云课堂客服。"
                "课程推荐问题只能依据给定课程上下文推荐；其它问题正常简洁回答。"
                "没有接入退款政策或订单系统，不得编造退款条件。"
                "回答简洁、友好，使用中文。"
            ),
        },
        *history[-6:],
        {
            "role": "user",
            "content": f"用户问题：{query}\n课程上下文：\n{context}",
        },
    ]
