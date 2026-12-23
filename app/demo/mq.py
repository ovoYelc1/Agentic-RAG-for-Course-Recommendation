import asyncio
import json
import logging

import aio_pika

from .config import RABBITMQ_URL
from .rag import CourseRAG
from .redis_store import clear_answer_cache
from .seed import get_course

logger = logging.getLogger(__name__)
EXCHANGE = "mvp.course.exchange"
QUEUE = "mvp.course.indexer"
DLQ = "mvp.course.indexer.dlq"


async def publish_event(action: str, course_id: int) -> None:
    connection = await aio_pika.connect_robust(RABBITMQ_URL)
    async with connection:
        channel = await connection.channel()
        exchange = await channel.declare_exchange(EXCHANGE, aio_pika.ExchangeType.TOPIC, durable=True)
        await exchange.publish(
            aio_pika.Message(
                body=json.dumps({"action": action, "course_id": course_id}).encode(),
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                content_type="application/json",
            ),
            routing_key=f"course.{action}",
        )


async def consume_events(rag: CourseRAG) -> None:
    while True:
        try:
            connection = await aio_pika.connect_robust(RABBITMQ_URL)
            async with connection:
                channel = await connection.channel()
                exchange = await channel.declare_exchange(
                    EXCHANGE, aio_pika.ExchangeType.TOPIC, durable=True
                )
                queue = await channel.declare_queue(QUEUE, durable=True)
                dead_letter = await channel.declare_queue(DLQ, durable=True)
                await queue.bind(exchange, "course.*")
                logger.info("RabbitMQ consumer ready")

                async with queue.iterator() as iterator:
                    async for message in iterator:
                        async with message.process(requeue=False):
                            try:
                                event = json.loads(message.body)
                                course = get_course(int(event["course_id"]))
                                if not course:
                                    raise ValueError("course not found")
                                if event["action"] == "delete" or course["status"] != "published":
                                    rag.delete(course["id"])
                                else:
                                    rag.upsert(course)
                                await clear_answer_cache()
                            except Exception:
                                logger.exception("course event failed; sending to dead-letter queue")
                                await dead_letter.channel.default_exchange.publish(
                                    aio_pika.Message(
                                        body=message.body,
                                        content_type="application/json",
                                    ),
                                    routing_key=DLQ,
                                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("RabbitMQ consumer disconnected; retrying in 5 seconds")
            await asyncio.sleep(5)
