import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))

from app.demo.mq import publish_event
from app.demo.seed import update_course


def main():
    parser = argparse.ArgumentParser(description="更新演示课程并发送 RabbitMQ 事件")
    parser.add_argument("--course-id", type=int, required=True)
    parser.add_argument("--title")
    parser.add_argument("--price", type=float)
    parser.add_argument("--description")
    parser.add_argument("--status", choices=("published", "archived"))
    args = parser.parse_args()
    course = update_course(
        args.course_id,
        title=args.title,
        price=args.price,
        description=args.description,
        status=args.status,
    )
    if not course:
        raise SystemExit("课程不存在")
    action = "delete" if course["status"] != "published" else "update"
    asyncio.run(publish_event(action, course["id"]))
    print(f"已更新 MySQL 并发布 course.{action}: {course['id']} {course['title']}")


if __name__ == "__main__":
    main()
